"""Deterministic 2-layer mini-OLMoE and mini-Qwen3-MoE fixture generator."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from transformers import (
    OlmoeConfig,
    OlmoeForCausalLM,
    PretrainedConfig,
    PreTrainedModel,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

PRESETS = ("mini-olmoe", "mini-qwen3-moe")


def build_preset_model(preset: str) -> tuple[PretrainedConfig, PreTrainedModel]:
    """Instantiates an uninitialized 2-layer HF model and config for `preset`."""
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
            tie_word_embeddings=False,
        )
        return cfg, OlmoeForCausalLM(cfg)

    if preset == "mini-qwen3-moe":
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
            tie_word_embeddings=False,
        )
        return cfg, Qwen3MoeForCausalLM(cfg)

    raise ValueError(f"Unknown preset={preset!r}; expected one of {PRESETS}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _init_deterministic_fp16_weights(model: PreTrainedModel, seed: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    state_dict: dict[str, torch.Tensor] = {}
    for name in sorted(model.state_dict().keys()):
        param = model.state_dict()[name]
        if "norm" in name and name.endswith(".weight"):
            tensor = 1.0 + 0.05 * torch.randn(param.shape, generator=gen, dtype=torch.float32)
        else:
            tensor = 0.02 * torch.randn(param.shape, generator=gen, dtype=torch.float32)
        state_dict[name] = tensor.to(dtype=torch.float16).contiguous()
    model.load_state_dict(state_dict, strict=True)
    return state_dict


def generate_mini_moe_fixture(
    preset: str,
    output_dir: str | Path,
    *,
    seed: int = 42,
    seq_len: int = 8,
    device: str | None = None,
) -> dict[str, Any]:
    """Generates `config.json`, `model.safetensors`, `reference_io.safetensors`, and `manifest.json`."""
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    hf_config, model = build_preset_model(preset)
    weights = _init_deterministic_fp16_weights(model, seed=seed)

    config_path = out_dir / "config.json"
    weights_path = out_dir / "model.safetensors"
    ref_io_path = out_dir / "reference_io.safetensors"
    manifest_path = out_dir / "manifest.json"

    hf_config.to_json_file(str(config_path))
    save_file(weights, str(weights_path))

    model = model.to(device=target_device, dtype=torch.float16).eval()

    input_gen = torch.Generator(device="cpu").manual_seed(seed + 1000)
    input_ids_cpu = torch.randint(
        0, hf_config.vocab_size, (1, seq_len), generator=input_gen, dtype=torch.long
    )
    decode_id_cpu = torch.randint(
        0, hf_config.vocab_size, (1, 1), generator=input_gen, dtype=torch.long
    )

    input_ids = input_ids_cpu.to(device=target_device)
    decode_input_id = decode_id_cpu.to(device=target_device)

    with torch.inference_mode():
        prefill_out = model(
            input_ids=input_ids,
            use_cache=True,
            output_hidden_states=True,
        )
        prefill_logits = prefill_out.logits
        prefill_next_token = prefill_logits[:, -1, :].argmax(dim=-1)

        decode_out = model(
            input_ids=decode_input_id,
            past_key_values=prefill_out.past_key_values,
            use_cache=True,
        )
        decode_logits = decode_out.logits
        decode_next_token = decode_logits[:, -1, :].argmax(dim=-1)

    ref_tensors: dict[str, torch.Tensor] = {
        "input_ids": input_ids_cpu.contiguous(),
        "decode_input_id": decode_id_cpu.contiguous(),
        "hidden_states.embed": prefill_out.hidden_states[0].detach().to("cpu").contiguous(),
        "hidden_states.layer_0": prefill_out.hidden_states[1].detach().to("cpu").contiguous(),
        "hidden_states.layer_1": prefill_out.hidden_states[2].detach().to("cpu").contiguous(),
        "prefill_logits": prefill_logits.detach().to("cpu").contiguous(),
        "prefill_next_token": prefill_next_token.detach().to("cpu").contiguous(),
        "decode_logits": decode_logits.detach().to("cpu").contiguous(),
        "decode_next_token": decode_next_token.detach().to("cpu").contiguous(),
    }

    for name, tensor in ref_tensors.items():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all().item():
            raise RuntimeError(f"Reference tensor `{name}` contains non-finite values")

    save_file(ref_tensors, str(ref_io_path))

    tracked_files = {
        p.name: {
            "size_bytes": p.stat().st_size,
            "sha256": _sha256_file(p),
        }
        for p in (config_path, weights_path, ref_io_path)
    }
    total_bytes = sum(meta["size_bytes"] for meta in tracked_files.values())
    manifest: dict[str, Any] = {
        "preset": preset,
        "seed": seed,
        "seq_len": seq_len,
        "dtype": "float16",
        "device": target_device,
        "files": tracked_files,
        "total_bytes": total_bytes,
    }
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic 2-layer mini-MoE FP16 fixtures and HF reference outputs."
    )
    parser.add_argument(
        "--preset",
        choices=[*PRESETS, "all"],
        default="all",
        help="Which preset fixture(s) to generate",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("fixtures"),
        help="Destination directory for generated fixture folders",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--seq-len", type=int, default=8, help="Prefill sequence length")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch execution device (defaults to cuda if available else cpu)",
    )
    args = parser.parse_args()

    selected = PRESETS if args.preset == "all" else (args.preset,)
    for preset in selected:
        target = args.output_dir / preset
        manifest = generate_mini_moe_fixture(
            preset,
            target,
            seed=args.seed,
            seq_len=args.seq_len,
            device=args.device,
        )
        size_mb = manifest["total_bytes"] / (1024.0 * 1024.0)
        print(
            f"Generated {preset} in {target} ({size_mb:.2f} MiB, device={manifest['device']})"
        )


if __name__ == "__main__":
    main()
