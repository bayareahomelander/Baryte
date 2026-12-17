"""End-to-end TransformerModel, baryte_generate CLI, telemetry, and tokenizer bridge tests (D1.6)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    OlmoeConfig,
    OlmoeForCausalLM,
    PreTrainedTokenizerFast,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

from eval.parity import assert_fp16_layer_parity, assert_greedy_parity
from tools.audit_real_model import run_streaming_audit
from tools.generate_mini_moe import build_preset_model
from tools.tokenize_bridge import (
    decode_token_ids,
    encode_prompt,
    parse_token_ids_arg,
    run_baryte_generate,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required for TransformerModel E2E tests"
)

# Elementwise logit tolerance shared by the parity gate and the margin and near-tie bounds derived from it.
_LOGIT_ATOL = 2e-3
_LOGIT_RTOL = 5e-3


def _generate_bin_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    bin_name = "baryte_generate.exe" if sys.platform == "win32" else "baryte_generate"
    for candidate in (
        repo_root / "build" / bin_name,
        repo_root / "build" / "Release" / bin_name,
        repo_root / "build" / "Debug" / bin_name,
    ):
        if candidate.is_file():
            return candidate
    pytest.skip(f"Missing {bin_name}; build `baryte_generate` first")


def _init_deterministic_weights(
    model: torch.nn.Module,
    *,
    seed: int,
    save_dtype: torch.dtype,
    tied: bool = False,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    state_dict: dict[str, torch.Tensor] = {}
    for name in sorted(model.state_dict().keys()):
        if tied and name == "lm_head.weight":
            continue
        param = model.state_dict()[name]
        if "norm" in name and name.endswith(".weight"):
            t = 1.0 + 0.05 * torch.randn(param.shape, generator=gen, dtype=torch.float32)
        else:
            t = 0.03 * torch.randn(param.shape, generator=gen, dtype=torch.float32)
        state_dict[name] = t.to(dtype=save_dtype).contiguous()

    if tied:
        # Mirror HF safetensors export: `lm_head.weight` is omitted on disk and tied to embed_tokens.
        load_dict = dict(state_dict)
        load_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]
        model.load_state_dict(load_dict, strict=True)
        model.tie_weights()
    else:
        model.load_state_dict(state_dict, strict=True)
    return state_dict


def _build_model_checkpoint(
    out_dir: Path,
    *,
    preset: str,
    save_dtype: torch.dtype,
    seed: int,
    tied: bool = False,
    eos_token_id: int | None = None,
) -> tuple[torch.nn.Module, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if tied:
        if preset == "mini-olmoe":
            cfg = OlmoeConfig(
                vocab_size=1024,
                hidden_size=512,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=4,
                num_experts=16,
                num_experts_per_tok=8,
                norm_topk_prob=False,
                rms_norm_eps=1e-5,
                rope_theta=10000.0,
                max_position_embeddings=256,
                tie_word_embeddings=True,
                eos_token_id=eos_token_id,
            )
            model = OlmoeForCausalLM(cfg)
        else:
            cfg = Qwen3MoeConfig(
                vocab_size=1024,
                hidden_size=512,
                intermediate_size=1024,
                moe_intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=16,
                num_key_value_heads=2,
                head_dim=128,
                num_experts=16,
                num_experts_per_tok=8,
                decoder_sparse_step=1,
                norm_topk_prob=True,
                rms_norm_eps=1e-6,
                rope_theta=1000000.0,
                max_position_embeddings=256,
                tie_word_embeddings=True,
                eos_token_id=eos_token_id,
            )
            model = Qwen3MoeForCausalLM(cfg)
    else:
        cfg, model = build_preset_model(preset)
        if eos_token_id is not None:
            cfg.eos_token_id = eos_token_id

    saved_state = _init_deterministic_weights(model, seed=seed, save_dtype=save_dtype, tied=tied)
    cfg.to_json_file(str(out_dir / "config.json"))
    save_file(saved_state, str(out_dir / "model.safetensors"))
    return model, cfg


def _hf_greedy_rollout(
    model: torch.nn.Module,
    prompt_ids: list[int],
    max_new_tokens: int,
    *,
    run_dtype: torch.dtype = torch.float16,
    forced_ids: list[int] | None = None,
) -> tuple[list[int], torch.Tensor, list[list[int]]]:
    """Runs HF greedy generation step-by-step, returning per-step argmax IDs, step logits, and expert counts.

    With `forced_ids` (for example Baryte's own greedy tokens), HF is teacher-forced on those tokens so every
    step's logits and routing share that prefix. The returned IDs remain HF's own per-step argmax.
    """
    if forced_ids is not None and len(forced_ids) != max_new_tokens:
        raise ValueError(f"forced_ids must hold {max_new_tokens} tokens, got {len(forced_ids)}")
    model = model.to(device="cuda", dtype=run_dtype).eval()
    num_layers = model.config.num_hidden_layers
    num_experts = model.config.num_experts
    top_k = model.config.num_experts_per_tok
    expert_counts = [[0] * num_experts for _ in range(num_layers)]

    hooks = []
    for layer_idx, layer in enumerate(model.model.layers):
        gate = layer.mlp.gate

        def _make_hook(l_idx: int):
            def _hook(_mod, _inp, out):
                logits = out.detach().float().reshape(-1, num_experts)
                probs = torch.softmax(logits, dim=-1)
                _, topk_ids = torch.sort(probs, dim=-1, descending=True, stable=True)
                topk_ids = topk_ids[:, :top_k].reshape(-1).cpu().tolist()
                for eid in topk_ids:
                    expert_counts[l_idx][eid] += 1

            return _hook

        hooks.append(gate.register_forward_hook(_make_hook(layer_idx)))

    generated: list[int] = []
    step_logits: list[torch.Tensor] = []
    try:
        with torch.inference_mode():
            inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
            out = model(input_ids=inp, use_cache=True)
            past_kv = out.past_key_values
            logits = out.logits[0, -1, :]
            for step in range(max_new_tokens):
                step_logits.append(logits.detach().float().cpu())
                next_id = int(logits.argmax(dim=-1).item())
                generated.append(next_id)
                if step + 1 < max_new_tokens:
                    feed_id = next_id if forced_ids is None else forced_ids[step]
                    dec_in = torch.tensor([[feed_id]], dtype=torch.long, device="cuda")
                    out = model(input_ids=dec_in, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                    logits = out.logits[0, -1, :]
    finally:
        for h in hooks:
            h.remove()

    return generated, torch.stack(step_logits, dim=0), expert_counts


def _run_cli(bin_path: Path, args: list[str]) -> dict:
    proc = subprocess.run([str(bin_path), *args], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, (
        f"baryte_generate failed (rc={proc.returncode})\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    return json.loads(proc.stdout)


@pytest.mark.parametrize("preset", ["mini-olmoe", "mini-qwen3-moe"])
@pytest.mark.parametrize(
    "save_dtype",
    [pytest.param(torch.float16, id="fp16"), pytest.param(torch.bfloat16, id="bf16")],
)
def test_end_to_end_greedy_parity_and_telemetry(
    tmp_path: Path, preset: str, save_dtype: torch.dtype
) -> None:
    bin_path = _generate_bin_path()
    ckpt_dir = tmp_path / f"{preset}_{str(save_dtype).split('.')[-1]}"
    seed = 77 if preset == "mini-olmoe" else 91
    model, cfg = _build_model_checkpoint(ckpt_dir, preset=preset, save_dtype=save_dtype, seed=seed)

    prompt_ids = [5, 19, 42, 107, 255, 88, 12, 301]
    max_new_tokens = 6
    logits_dump = tmp_path / "baryte_logits.safetensors"
    payload = _run_cli(
        bin_path,
        [
            "--model-dir",
            str(ckpt_dir),
            "--token-ids",
            ",".join(str(x) for x in prompt_ids),
            "--max-new-tokens",
            str(max_new_tokens),
            "--ignore-eos",
            "--telemetry",
            "--dump-logits",
            str(logits_dump),
        ],
    )

    assert payload["model_type"] == cfg.model_type
    assert payload["tied_word_embeddings"] is False
    assert payload["prompt_token_ids"] == prompt_ids
    assert payload["stop_reason"] == "max_new_tokens"

    # Teacher-force HF on Baryte's greedy tokens so logits and routing compare on one shared prefix
    _, hf_logits, hf_expert_counts = _hf_greedy_rollout(
        model,
        prompt_ids,
        max_new_tokens,
        run_dtype=torch.float16,
        forced_ids=payload["generated_token_ids"],
    )

    baryte_logits = load_file(str(logits_dump))["step_logits"]
    assert baryte_logits.shape == hf_logits.shape

    # Scale-aware logit parity + KL divergence check across all prefill + decode steps
    label = f"{preset}-{save_dtype}-e2e-logits"
    report = assert_fp16_layer_parity(
        baryte_logits,
        hf_logits,
        atol=_LOGIT_ATOL,
        rtol=_LOGIT_RTOL,
        max_token_rel_rmse=2e-3,
        min_cosine_sim=0.9999,
        max_kl=1e-4,
        label=label,
    )
    assert report.kl_div is not None and report.kl_div <= 1e-4

    # Exact top-2 diagnostics, plus greedy and margin agreement with HF within the parity bound
    assert_greedy_parity(
        payload["generated_token_ids"],
        payload["steps"],
        baryte_logits,
        hf_logits,
        atol=_LOGIT_ATOL,
        rtol=_LOGIT_RTOL,
        label=label,
    )

    # Verify telemetry activation peaks & exact routing histograms
    telem = payload["telemetry"]
    assert telem["embed_out"]["nonfinite_count"] == 0
    assert telem["final_norm_out"]["nonfinite_count"] == 0
    assert telem["logits"]["nonfinite_count"] == 0
    assert telem["embed_out"]["max_abs"] > 0.0
    assert telem["logits"]["rms"] > 0.0

    # Prefill (len=8) + 5 decode steps (final generated token doesn't need another forward pass)
    expected_routed_tokens = len(prompt_ids) + (max_new_tokens - 1)
    assert len(telem["layers"]) == cfg.num_hidden_layers
    for l_idx, layer_telem in enumerate(telem["layers"]):
        assert layer_telem["layer"] == l_idx
        assert layer_telem["is_moe"] is True
        assert layer_telem["post_attn_residual"]["nonfinite_count"] == 0
        assert layer_telem["post_mlp_output"]["nonfinite_count"] == 0
        assert layer_telem["routed_tokens"] == expected_routed_tokens
        counts = layer_telem["expert_counts"]
        assert sum(counts) == expected_routed_tokens * cfg.num_experts_per_tok
        assert layer_telem["busy_experts"] == sum(1 for c in counts if c > 0)
        assert layer_telem["tallest_bucket"] == max(counts)
        assert counts == hf_expert_counts[l_idx]


def test_tied_word_embeddings_greedy_parity(tmp_path: Path) -> None:
    bin_path = _generate_bin_path()
    ckpt_dir = tmp_path / "mini_olmoe_tied"
    model, _ = _build_model_checkpoint(
        ckpt_dir, preset="mini-olmoe", save_dtype=torch.float16, seed=123, tied=True
    )

    # Confirm `lm_head.weight` is genuinely omitted on disk
    disk_tensors = load_file(str(ckpt_dir / "model.safetensors"))
    assert "lm_head.weight" not in disk_tensors

    prompt_ids = [3, 14, 15, 92, 65]
    logits_dump = tmp_path / "tied_logits.safetensors"
    payload = _run_cli(
        bin_path,
        [
            "--model-dir",
            str(ckpt_dir),
            "--token-ids",
            ",".join(str(x) for x in prompt_ids),
            "--max-new-tokens",
            "5",
            "--ignore-eos",
            "--dump-logits",
            str(logits_dump),
        ],
    )

    assert payload["tied_word_embeddings"] is True
    _, hf_logits, _ = _hf_greedy_rollout(
        model, prompt_ids, max_new_tokens=5, forced_ids=payload["generated_token_ids"]
    )
    baryte_logits = load_file(str(logits_dump))["step_logits"]
    assert_fp16_layer_parity(
        baryte_logits,
        hf_logits,
        atol=_LOGIT_ATOL,
        rtol=_LOGIT_RTOL,
        max_token_rel_rmse=2e-3,
        min_cosine_sim=0.9999,
        max_kl=1e-4,
        label="mini-olmoe-tied",
    )
    assert_greedy_parity(
        payload["generated_token_ids"],
        payload["steps"],
        baryte_logits,
        hf_logits,
        atol=_LOGIT_ATOL,
        rtol=_LOGIT_RTOL,
        label="mini-olmoe-tied",
    )


def test_sampling_determinism_and_eos_stopping(tmp_path: Path) -> None:
    bin_path = _generate_bin_path()
    ckpt_dir = tmp_path / "mini_olmoe_eos"
    model, _ = _build_model_checkpoint(
        ckpt_dir, preset="mini-olmoe", save_dtype=torch.float16, seed=55
    )

    prompt_ids = [10, 20, 30, 40]
    hf_ids, _, _ = _hf_greedy_rollout(model, prompt_ids, max_new_tokens=4)

    # Rewrite config.json with eos_token_id set to the 2nd generated greedy token
    cfg_path = ckpt_dir / "config.json"
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["eos_token_id"] = hf_ids[1]
    cfg_path.write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")

    # Without --ignore-eos: stops right after generating hf_ids[1]
    eos_res = _run_cli(
        bin_path,
        [
            "--model-dir",
            str(ckpt_dir),
            "--token-ids",
            "10,20,30,40",
            "--max-new-tokens",
            "6",
        ],
    )
    assert eos_res["stop_reason"] == "eos"
    assert eos_res["generated_token_ids"] == hf_ids[:2]

    # Seeded temperature + top-k + top-p sampling is repeatable across runs
    sample_args = [
        "--model-dir",
        str(ckpt_dir),
        "--token-ids",
        "10,20,30,40",
        "--max-new-tokens",
        "6",
        "--temperature",
        "0.9",
        "--top-k",
        "8",
        "--top-p",
        "0.9",
        "--seed",
        "2026",
        "--ignore-eos",
    ]
    run1 = _run_cli(bin_path, sample_args)
    run2 = _run_cli(bin_path, sample_args)
    assert run1["generated_token_ids"] == run2["generated_token_ids"]
    assert len(run1["generated_token_ids"]) == 6


def test_tokenize_bridge_offline_roundtrip_and_cli_run(tmp_path: Path) -> None:
    bin_path = _generate_bin_path()
    ckpt_dir = tmp_path / "mini_olmoe_tok"
    _build_model_checkpoint(ckpt_dir, preset="mini-olmoe", save_dtype=torch.float16, seed=33)

    # Save a tiny offline WordLevel HF tokenizer directly in ckpt_dir (zero network access)
    vocab = {"<unk>": 0, "<eos>": 1, "hello": 2, "baryte": 3, "moe": 4, "engine": 5}
    for i in range(6, 1024):
        vocab[f"tok{i}"] = i
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="<unk>",
        eos_token="<eos>",
    )
    fast_tok.save_pretrained(str(ckpt_dir))

    # Unit checks for bridge helpers
    ids = encode_prompt(fast_tok, "hello baryte moe engine", add_special_tokens=False)
    assert ids == [2, 3, 4, 5]
    assert parse_token_ids_arg("2, 3, 4, 5") == [2, 3, 4, 5]
    assert parse_token_ids_arg("[2, 3, 4, 5]") == [2, 3, 4, 5]
    assert decode_token_ids(fast_tok, ids) == "hello baryte moe engine"

    # End-to-end `run_baryte_generate` via Python API
    payload = run_baryte_generate(
        ckpt_dir,
        "hello baryte moe",
        baryte_bin=bin_path,
        max_new_tokens=3,
        ignore_eos=True,
        add_special_tokens=False,
    )
    assert payload["prompt_token_ids"] == [2, 3, 4]
    assert len(payload["generated_token_ids"]) == 3
    assert isinstance(payload["generated_text"], str) and len(payload["generated_text"]) > 0

    # End-to-end CLI subcommands (`encode` + `decode`)
    bridge_script = Path(__file__).resolve().parents[2] / "python" / "tools" / "tokenize_bridge.py"
    enc_proc = subprocess.run(
        [
            sys.executable,
            str(bridge_script),
            "encode",
            "--model",
            str(ckpt_dir),
            "--text",
            "hello baryte",
            "--no-special-tokens",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert enc_proc.stdout.strip() == "2,3"

    dec_proc = subprocess.run(
        [
            sys.executable,
            str(bridge_script),
            "decode",
            "--model",
            str(ckpt_dir),
            "--token-ids",
            "2,3,4",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert dec_proc.stdout.strip() == "hello baryte moe"


@pytest.mark.parametrize("preset", ["mini-olmoe", "mini-qwen3-moe"])
def test_streaming_audit_matches_hf_and_metrics(tmp_path: Path, preset: str) -> None:
    ckpt_dir = tmp_path / f"audit_{preset}"
    model, cfg = _build_model_checkpoint(
        ckpt_dir, preset=preset, save_dtype=torch.bfloat16, seed=202
    )
    prompts = [
        {"domain": "wikitext", "id": "p0", "token_ids": [5, 11, 23, 47, 91, 13, 64, 7]},
        {"domain": "code", "id": "p1", "token_ids": [9, 17, 31, 55, 81, 102, 2, 18, 44]},
    ]
    report = run_streaming_audit(
        ckpt_dir,
        tokenized_prompts=prompts,
        device="cuda",
        use_tokenizer=False,
        include_last_logits=True,
    )

    assert report["model_type"] == cfg.model_type
    assert report["runtime"]["total_tokens"] == 17
    assert report["runtime"]["peak_vram_mib"] < 6000.0
    assert report["summary"]["weights_overflow_gt_fp16_max"] == 0
    assert report["summary"]["fp16_global_nonfinite_count"] == 0
    assert report["summary"]["final_logits_bf16_vs_fp16"]["cosine_sim"] >= 0.999
    assert len(report["layers"]) == cfg.num_hidden_layers

    # Verify streaming BF16 logits match live HF BF16 model tightly (including near-tie awareness)
    model_bf16 = model.to(device="cuda", dtype=torch.bfloat16).eval()
    hf_last_logits = []
    with torch.inference_mode():
        for idx, p in enumerate(prompts):
            hf_out = model_bf16(
                input_ids=torch.tensor([p["token_ids"]], dtype=torch.long, device="cuda")
            )
            lg = hf_out.logits[0, -1].float().cpu()
            hf_last_logits.append(lg)
            top2 = torch.topk(lg, k=2)
            hf_margin = float((top2.values[0] - top2.values[1]).item())
            if hf_margin > 2e-2:
                assert report["prompt_next_tokens"][idx]["bf16_top1"] == int(top2.indices[0].item())
            else:
                assert report["prompt_next_tokens"][idx]["bf16_top1"] in {
                    int(top2.indices[0].item()),
                    int(top2.indices[1].item()),
                }

    assert_fp16_layer_parity(
        report["last_logits_bf16"],
        torch.stack(hf_last_logits, dim=0),
        atol=2e-2,
        rtol=2e-2,
        max_token_rel_rmse=1e-2,
        min_cosine_sim=0.9999,
        max_kl=1e-4,
        label=f"audit-{preset}-bf16-vs-hf",
    )

    for lr in report["layers"]:
        routing = lr["routing"]
        assert routing["all"]["routed_tokens"] == 17
        assert routing["all"]["total_assignments"] == 17 * cfg.num_experts_per_tok
        assert routing["bf16_vs_fp16_topk_set_overlap"] >= 0.9
        kv = lr["kv_outliers"]
        assert kv["k_post_rope"]["int4_per_channel_rel_rmse"] > 0.0
        assert kv["v"]["int4_per_token_rel_rmse"] > 0.0

