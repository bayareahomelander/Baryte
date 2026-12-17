"""Thin Hugging Face tokenizer bridge for `baryte_generate` (`encode`, `decode`, `run`)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer, PreTrainedTokenizerBase


def load_tokenizer(model_or_tokenizer: str | Path) -> PreTrainedTokenizerBase:
    """Loads a Hugging Face tokenizer from a local directory or repo ID."""
    return AutoTokenizer.from_pretrained(str(model_or_tokenizer))


def parse_token_ids_arg(raw: str) -> list[int]:
    """Parses either comma-separated integers (`1,2,3`) or a JSON integer list (`[1, 2, 3]`)."""
    text = raw.strip()
    if not text:
        return []
    if text.startswith("["):
        parsed = json.loads(text)
        if not isinstance(parsed, list) or not all(
            isinstance(x, int) and not isinstance(x, bool) for x in parsed
        ):
            raise ValueError("JSON token ID input must be a list of integers")
        return [int(x) for x in parsed]
    ids: list[int] = []
    for part in text.split(","):
        piece = part.strip()
        if not piece:
            raise ValueError(f"Empty token ID entry in {raw!r}")
        ids.append(int(piece))
    return ids


def encode_prompt(
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    *,
    add_special_tokens: bool = True,
    apply_chat_template: bool = False,
) -> list[int]:
    """Encodes a text prompt to a list of integer token IDs."""
    if apply_chat_template:
        messages = [{"role": "user", "content": text}]
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return [int(x) for x in tokenizer.encode(rendered, add_special_tokens=False)]
    return [int(x) for x in tokenizer.encode(text, add_special_tokens=add_special_tokens)]


def decode_token_ids(
    tokenizer: PreTrainedTokenizerBase,
    token_ids: list[int],
    *,
    skip_special_tokens: bool = True,
) -> str:
    """Decodes integer token IDs back to text."""
    return str(tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens))


def find_baryte_generate_bin(explicit_path: str | Path | None = None) -> Path:
    """Locates the compiled `baryte_generate` executable."""
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.is_file():
            raise FileNotFoundError(f"baryte_generate binary not found at: {p}")
        return p

    repo_root = Path(__file__).resolve().parents[2]
    bin_name = "baryte_generate.exe" if sys.platform == "win32" else "baryte_generate"
    for candidate in (
        repo_root / "build" / bin_name,
        repo_root / "build" / "Release" / bin_name,
        repo_root / "build" / "Debug" / bin_name,
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Could not locate {bin_name} under {repo_root / 'build'}")


def run_baryte_generate(
    model_dir: str | Path,
    prompt_text: str,
    *,
    tokenizer_path: str | Path | None = None,
    baryte_bin: str | Path | None = None,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int = 0,
    ignore_eos: bool = False,
    telemetry: bool = False,
    add_special_tokens: bool = True,
    apply_chat_template: bool = False,
    skip_special_tokens: bool = True,
) -> dict[str, Any]:
    """Encodes `prompt_text`, invokes `baryte_generate`, and decodes generated token IDs."""
    tokenizer = load_tokenizer(tokenizer_path or model_dir)
    prompt_ids = encode_prompt(
        tokenizer,
        prompt_text,
        add_special_tokens=add_special_tokens,
        apply_chat_template=apply_chat_template,
    )
    if not prompt_ids:
        raise ValueError("Tokenizer encoded prompt to zero token IDs")

    exe = find_baryte_generate_bin(baryte_bin)
    cmd = [
        str(exe),
        "--model-dir",
        str(model_dir),
        "--token-ids",
        ",".join(str(x) for x in prompt_ids),
        "--max-new-tokens",
        str(max_new_tokens),
        "--temperature",
        str(temperature),
        "--top-k",
        str(top_k),
        "--top-p",
        str(top_p),
        "--seed",
        str(seed),
    ]
    if ignore_eos:
        cmd.append("--ignore-eos")
    if telemetry:
        cmd.append("--telemetry")

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"baryte_generate failed (exit={proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )

    payload: dict[str, Any] = json.loads(proc.stdout)
    generated_ids = [int(x) for x in payload["generated_token_ids"]]
    all_ids = [int(x) for x in payload["all_token_ids"]]
    payload["prompt_text"] = prompt_text
    payload["generated_text"] = decode_token_ids(
        tokenizer, generated_ids, skip_special_tokens=skip_special_tokens
    )
    payload["full_text"] = decode_token_ids(
        tokenizer, all_ids, skip_special_tokens=skip_special_tokens
    )
    return payload


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Thin Hugging Face tokenizer bridge for `baryte_generate`."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_enc = subparsers.add_parser("encode", help="Encode text prompt to comma-separated token IDs")
    p_enc.add_argument("--model", required=True, help="HF model ID or local tokenizer directory")
    p_enc.add_argument("--text", required=True, help="Input prompt text")
    p_enc.add_argument("--no-special-tokens", action="store_true")
    p_enc.add_argument("--chat-template", action="store_true")
    p_enc.add_argument("--json", action="store_true", help="Print JSON payload instead of CSV")

    p_dec = subparsers.add_parser("decode", help="Decode comma-separated or JSON token IDs to text")
    p_dec.add_argument("--model", required=True, help="HF model ID or local tokenizer directory")
    p_dec.add_argument("--token-ids", required=True, help="Comma-separated IDs or JSON int list")
    p_dec.add_argument("--keep-special-tokens", action="store_true")

    p_run = subparsers.add_parser(
        "run", help="Encode prompt, run `baryte_generate`, and decode generated tokens"
    )
    p_run.add_argument("--model-dir", required=True, help="Local checkpoint directory")
    p_run.add_argument("--tokenizer", default=None, help="Tokenizer dir/ID (defaults to --model-dir)")
    p_run.add_argument("--text", required=True, help="Input prompt text")
    p_run.add_argument("--baryte-bin", default=None, help="Path to baryte_generate executable")
    p_run.add_argument("--max-new-tokens", type=int, default=32)
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--top-k", type=int, default=0)
    p_run.add_argument("--top-p", type=float, default=1.0)
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--ignore-eos", action="store_true")
    p_run.add_argument("--telemetry", action="store_true")
    p_run.add_argument("--no-special-tokens", action="store_true")
    p_run.add_argument("--chat-template", action="store_true")
    p_run.add_argument("--keep-special-tokens", action="store_true")
    p_run.add_argument("--json", action="store_true", help="Emit full JSON output")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "encode":
        tok = load_tokenizer(args.model)
        ids = encode_prompt(
            tok,
            args.text,
            add_special_tokens=not args.no_special_tokens,
            apply_chat_template=args.chat_template,
        )
        if args.json:
            print(json.dumps({"token_ids": ids}))
        else:
            print(",".join(str(x) for x in ids))
        return 0

    if args.command == "decode":
        tok = load_tokenizer(args.model)
        ids = parse_token_ids_arg(args.token_ids)
        print(decode_token_ids(tok, ids, skip_special_tokens=not args.keep_special_tokens))
        return 0

    if args.command == "run":
        payload = run_baryte_generate(
            args.model_dir,
            args.text,
            tokenizer_path=args.tokenizer,
            baryte_bin=args.baryte_bin,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
            ignore_eos=args.ignore_eos,
            telemetry=args.telemetry,
            add_special_tokens=not args.no_special_tokens,
            apply_chat_template=args.chat_template,
            skip_special_tokens=not args.keep_special_tokens,
        )
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(payload["generated_text"])
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
