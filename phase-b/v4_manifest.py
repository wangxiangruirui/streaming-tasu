"""Shared initialization verification, RunManifest provenance and config schema for v4."""
from __future__ import annotations

import datetime
import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path
import torch

STREAM_ROOT = Path(__file__).resolve().parents[1]
FULL_TC = STREAM_ROOT / "full-test-clean"
DRIVER = FULL_TC / "driver"
MULTITASK = FULL_TC / "runtime/Multitask"
ACOUSTIC_CKPT = FULL_TC / "assets/best_streaming_ctc.pt"
SV_DIR = Path("/aistor/sjtu/hpc_stor01/home/yangyi/model/SenseVoiceSmall")
QWEN_DIR = Path("/aistor/sjtu/hpc_stor01/home/yangyi/model/Qwen2.5-1.5B-Instruct")
INIT_PROJECTOR = Path("/aistor/sjtu/hpc_stor01/home/wangxiangrui/tasu-reproduction/ckpt/half_audio_finetuned/pytorch_model.bin")
SCORE_PY = Path("/aistor/sjtu/hpc_stor01/home/wangxiangrui/tasu-reproduction/bench-tools/score.py")

if str(DRIVER) not in sys.path:
    sys.path.insert(0, str(DRIVER))

from tasu_v31_acoustic import CHUNK, EXPECTED_ACOUSTIC_SHA256, HISTORY_FLOOR, RIGHT_CONTEXT
from v4_data import sha256
from v4_model import FULL, OFF, PROTOCOL, TARGETS, V4, verify_public_init_paths

V4_VS_FULL_DIFF = {
    "shared": [
        "Same frozen non-distilled SenseVoice v3.1 e32 acoustic encoder (C=11, R=1, history_floor=30)",
        "Same public half_audio_finetuned projector initialization (fp32, trainable)",
        "Same Qwen2.5-1.5B-Instruct frozen base weights (bf16) + fresh LoRA (r=16, alpha=32, dropout=0.05)",
        "Same per-chunk psd_with_compressed_blank (blank_threshold=0.90, min_blank_run=3, keep_trailing_blank=True)",
        "Same audited MFA dataset order, AdamW optimizer, token-normalized DDP updates, greedy decoding, no rerank/revise",
    ],
    "differences": {
        "template": {
            "V4-MFA": "Interleaved single-turn chunk stream: H + [A_i, CHUNK_END, delta_Y_i, WAIT]*K + AUDIO_END + EOS",
            "FULL": "Original single-turn full-utterance prompt: BEFORE + concat(A_1..A_K) + AFTER + Y + EOS",
        },
        "context_visibility": {
            "V4-MFA": "Causal chunk-by-chunk access; each chunk emits complete words using only audio arrived so far",
            "FULL": "Full-utterance audio rows visible before generating the first text token",
        },
        "control_parameters": {
            "V4-MFA": "4 trainable float32 tensors: control.chunk_end, control.audio_end, control.wait, lm_head.wait_row",
            "FULL": "0 extra control parameters; only EOS terminates generation",
        },
        "supervised_positions_per_utterance": {
            "V4-MFA": "U text tokens + K WAIT decisions + 1 EOS",
            "FULL": "U text tokens + 1 EOS",
        },
    },
}


def verify_sensevoice_assets(sv_dir: Path) -> dict:
    sv_dir = Path(sv_dir).resolve()
    tokens_path = sv_dir / "tokens.json"
    mvn_path = sv_dir / "am.mvn"
    if not tokens_path.is_file() or not mvn_path.is_file():
        raise FileNotFoundError(f"Missing SenseVoice tokens.json or am.mvn in {sv_dir}")
    tokens = json.loads(tokens_path.read_text(encoding="utf-8"))
    if len(tokens) != 25055 or tokens[0] != "<unk>":
        raise ValueError(f"Unexpected SenseVoice vocabulary in {tokens_path}: len={len(tokens)}, first={tokens[:3]}")
    return {
        "sv_dir": str(sv_dir),
        "vocab_size": len(tokens),
        "blank_id": 0,
        "blank_symbol": tokens[0],
        "tokens_sha256": sha256(tokens_path),
        "mvn_sha256": sha256(mvn_path),
    }


def verify_qwen_assets(qwen_dir: Path) -> dict:
    qwen_dir = Path(qwen_dir).resolve()
    cfg_path = qwen_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("hidden_size") != 1536 or cfg.get("eos_token_id") != 151645:
        raise ValueError(f"Unexpected Qwen config in {cfg_path}")
    tok_files = sorted(qwen_dir.glob("tokenizer*.json"))
    if not tok_files:
        raise FileNotFoundError(f"Missing tokenizer JSON files in {qwen_dir}")
    weight_files = sorted(
        list(qwen_dir.glob("*.safetensors"))
        + list(qwen_dir.glob("pytorch_model*.bin"))
        + list(qwen_dir.glob("*.index.json"))
    )
    if not weight_files:
        raise FileNotFoundError(f"Missing base Qwen weight files in {qwen_dir}")
    return {
        "qwen_dir": str(qwen_dir),
        "hidden_size": cfg["hidden_size"],
        "vocab_size": cfg["vocab_size"],
        "eos_token_id": cfg["eos_token_id"],
        "config_sha256": sha256(cfg_path),
        "tokenizer_files": {p.name: sha256(p) for p in tok_files},
        "weight_files": {p.name: sha256(p) for p in weight_files},
    }


def compute_identity(
    *,
    acoustic_ckpt: Path,
    sv_dir: Path,
    qwen_dir: Path,
    projector_file: Path,
    experiment: str,
    verify_acoustic_sha256: str | None = EXPECTED_ACOUSTIC_SHA256,
) -> tuple[dict, dict]:
    """Verify all initialization artifacts and return (compact_identity, detailed_sources)."""
    verify_public_init_paths(qwen_dir, projector_file)
    acoustic_ckpt = Path(acoustic_ckpt).resolve()
    if not acoustic_ckpt.is_file():
        raise FileNotFoundError(f"Missing acoustic checkpoint: {acoustic_ckpt}")
    acoustic_sha = sha256(acoustic_ckpt)
    if verify_acoustic_sha256 is not None and acoustic_sha != verify_acoustic_sha256:
        raise ValueError(
            f"Acoustic checkpoint SHA-256 mismatch for {acoustic_ckpt}: "
            f"expected {verify_acoustic_sha256}, got {acoustic_sha}"
        )
    sv_info = verify_sensevoice_assets(sv_dir)
    qwen_info = verify_qwen_assets(qwen_dir)
    projector_path = Path(projector_file).resolve()
    projector_sha = sha256(projector_path)

    identity = {
        "protocol": PROTOCOL,
        "experiment": experiment,
        "acoustic_sha256": acoustic_sha,
        "tokens_sha256": sv_info["tokens_sha256"],
        "mvn_sha256": sv_info["mvn_sha256"],
        "projector_sha256": projector_sha,
        "qwen_config_sha256": qwen_info["config_sha256"],
        "qwen_tokenizer_files": qwen_info["tokenizer_files"],
        "qwen_weight_files": qwen_info["weight_files"],
        "chunk_frames": CHUNK,
        "right_frames": RIGHT_CONTEXT,
        "history_floor_frames": HISTORY_FLOOR,
        "compression": {
            "scope": "chunk",
            "blank_threshold": 0.90,
            "min_blank_run": 3,
            "keep_trailing_blank": True,
        },
        "lora": (
            {"init": "fresh", "rank": 16, "alpha": 32, "dropout": 0.05, "target_modules": TARGETS}
            if experiment in (V4, FULL)
            else None
        ),
    }
    sources = {
        "acoustic_checkpoint": {"path": str(acoustic_ckpt), "sha256": acoustic_sha},
        "sensevoice": sv_info,
        "projector": {"path": str(projector_path), "sha256": projector_sha},
        "qwen": qwen_info,
    }
    return identity, sources


def _git(root: Path, *args: str) -> str | None:
    try:
        out = subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def collect_environment(root: Path, device: torch.device) -> dict:
    import transformers
    import peft

    env = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hostname": platform.node(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "device": str(device),
        "git_branch": _git(root, "branch", "--show-current"),
        "git_head": _git(root, "rev-parse", "HEAD"),
        "git_status_short": (_git(root, "status", "--porcelain") or "").splitlines(),
    }
    try:
        import torch_npu
        env["torch_npu"] = torch_npu.__version__
        if device.type == "npu":
            env["device_name"] = torch.npu.get_device_name(device.index or 0)
    except Exception:
        pass
    if device.type == "cuda":
        env["device_name"] = torch.cuda.get_device_name(device.index or 0)
    return env


def build_recipe(experiment: str, args, world: int) -> dict:
    return {
        "experiment": experiment,
        "protocol": PROTOCOL,
        "seed": int(args.seed),
        "acoustic": {
            "model": "v31_e32_non_distilled",
            "frozen": True,
            "chunk_frames": CHUNK,
            "right_frames": RIGHT_CONTEXT,
            "history_floor_frames": HISTORY_FLOOR,
        },
        "alignment": {"source": "mfa", "owner": "word_end", "time_unit": "sample", "sample_rate": 16000,
                      "delay_ms": getattr(args, "mfa_delay_ms", 0)},
        "compression": {"scope": "chunk", "blank_threshold": 0.90, "min_blank_run": 3, "keep_trailing_blank": True},
        "projector": {"init": "half_audio_finetuned", "trainable": experiment != OFF, "dtype": "float32"},
        "qwen": {"init": "Qwen2.5-1.5B-Instruct", "frozen_base": True, "dtype": "bfloat16"},
        "lora": (
            {"init": "fresh", "rank": 16, "alpha": 32, "dropout": 0.05, "target_modules": TARGETS}
            if experiment != OFF
            else None
        ),
        "control": {
            "train_wait_input": experiment == V4,
            "train_wait_output": experiment == V4,
            "train_boundary_vectors": experiment == V4,
        },
        "train": {
            "epochs": int(args.epochs),
            "world_size": int(world),
            "batch_size_per_rank": int(args.batch_size),
            "grad_accum": int(args.accum),
            "effective_global_batch": int(world * args.batch_size * args.accum),
            "warmup_updates": int(args.warmup),
            "save_interval": int(args.interval),
            "stop_after": int(args.stop_after),
        },
        "lr": {
            "projector": float(args.lr_projector),
            "lora": float(args.lr_lora),
            "control": float(args.lr_control),
        },
        "loss": {"text": 1.0, "wait": 1.0 if experiment == V4 else 0.0, "eos": 1.0, "distillation": 0.0},
        "decode": {"method": "greedy", "revise": False, "rerank": False, "tail_text": False},
    }


def write_run_manifest(work: Path, run_id: str, experiment: str, args, identity: dict, sources: dict,
                       raw, world: int, argv: list[str]) -> Path:
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "checks").mkdir(exist_ok=True)
    (work / "checkpoints").mkdir(exist_ok=True)
    (work / "eval").mkdir(exist_ok=True)

    recipe = build_recipe(experiment, args, world)
    trainable = raw.trainable()
    trainable_summary = {
        name: {"shape": list(p.shape), "dtype": str(p.dtype), "numel": int(p.numel())}
        for name, p in trainable.items()
    }
    group_counts = {
        k: {"tensors": len(ps), "numel": int(sum(p.numel() for p in ps))}
        for k, ps in raw.groups().items()
    } if experiment != OFF else {}

    manifest = {
        "run_id": run_id,
        "protocol": PROTOCOL,
        "experiment": experiment,
        "seed": int(args.seed),
        "resume_from": str(args.resume) if getattr(args, "resume", None) else None,
        "manifest": {
            "path": str(Path(args.manifest).resolve()),
            "sha256": sha256(Path(args.manifest)),
        },
        "sources": sources,
        "identity": identity,
        "mapping": raw.mapping,
        "control_diagnostics_init": raw.control_diagnostics(),
        "trainable_groups": group_counts,
        "trainable_total_numel": int(sum(p.numel() for p in trainable.values())),
        "trainable_parameters": sorted(trainable_summary.keys()),
        "recipe": recipe,
        "v4_vs_full_comparison": V4_VS_FULL_DIFF,
        "environment": collect_environment(STREAM_ROOT, raw.device),
        "command": shlex.join(argv),
        "artifacts_dir": str(work.resolve()),
    }
    manifest_path = work / "manifest.json"
    if getattr(args, "resume", None):
        if not manifest_path.is_file() or not (work / "config.yaml").is_file():
            raise FileNotFoundError("Cannot resume without the original manifest.json and config.yaml")
        return write_resume_attempt(work, manifest, argv)

    # A check-only invocation must never replace a training run or a previous check.
    if manifest_path.exists() or (work / "config.yaml").exists() or (work / "checks/real_check.json").exists():
        raise FileExistsError(f"Existing run {work}; choose a new --run-id or resume training")
    with manifest_path.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")

    try:
        import yaml
        cfg_text = yaml.safe_dump(recipe, sort_keys=False, allow_unicode=True)
    except ImportError:
        cfg_text = json.dumps(recipe, indent=2, ensure_ascii=False) + "\n"
    with (work / "config.yaml").open("x", encoding="utf-8") as f:
        f.write(cfg_text)

    with (work / "commands.txt").open("a", encoding="utf-8") as f:
        f.write(f"[{manifest['environment']['timestamp_utc']}] {shlex.join(argv)}\n")
    return manifest_path


def write_resume_attempt(work: Path, record: dict, argv: list[str]) -> Path:
    """Append a verified resume record under resume/ without overwriting manifest.json or config.yaml."""
    resume_dir = Path(work) / "resume"
    resume_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(resume_dir.glob("attempt-*.json"))
    next_idx = len(existing) + 1
    while (resume_dir / f"attempt-{next_idx:03d}.json").exists():
        next_idx += 1
    attempt_path = resume_dir / f"attempt-{next_idx:03d}.json"
    with attempt_path.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    with (Path(work) / "commands.txt").open("a", encoding="utf-8") as f:
        f.write(f"[{record['environment']['timestamp_utc']}] RESUME {shlex.join(argv)}\n")
    return attempt_path
