"""Check the historical TASU inputs without importing Torch or accessing an accelerator."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "online"))
from eval_v4 import sha256

LOCK = json.loads(Path(__file__).with_name("lock.json").read_text(encoding="utf-8"))
MANIFESTS = ("train.jsonl", "shortrun_10000.jsonl", "dev-clean.jsonl", "dev-other.jsonl")


def check(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{path}: SHA-256 {actual}, expected {expected}")


def restore(source, destination):
    """Recreate the 2026-12-15 JSONL layout only if ALL bytes match the archived hashes."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "manifests"
        staged.mkdir()
        for name in MANIFESTS:
            with (source / name).open("rb") as src, (staged / name).open("xb") as out:
                for line in src:
                    if b'"audio_transform":' in line and b'"verification":' in line:
                        row = json.loads(line)
                        transform = row["audio_transform"]
                        if transform.get("verification") != "observed_length_rule" or "prefix_sha256" in transform:
                            raise ValueError(f"{name}: do not remove PCM verification evidence")
                        del transform["verification"]
                        line = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                    out.write(line)
            check(staged / name, LOCK["manifests"][name])
        staged.rename(destination)


def snapshot(arm, path, archived=False):
    meta = json.loads((path / "snapshot.json").read_text(encoding="utf-8"))
    small = arm.endswith("10k")
    manifest = "shortrun_10000.jsonl" if small else "train.jsonl"
    expected = dict(experiment="FULL" if arm.startswith("full") else "V4-MFA",
                    world=8 if small else 4, batch=4, accum=3 if small else 6,
                    warmup=20 if small else 200, seed=42, epochs=2,
                    manifest=LOCK["manifests"][manifest])
    for key, value in expected.items():
        if meta[key] != value:
            raise ValueError(f"{path}: expected {key}={value}, got {meta[key]}")
    if meta.get("mfa_delay_ms", 0) != {"d60": 60, "d120": 120}.get(arm, 0):
        raise ValueError(f"{path}: wrong delay for {arm}")
    if (meta["progress"]["step"], meta["progress"]["sentences"]) != (
            (210, 20000) if small else (5860, 562480)):
        raise ValueError(f"{path}: incomplete training")
    digest = meta["files"]["weights.pt"]
    if archived and digest != LOCK["snapshots"][arm]["weights.pt"]:
        raise ValueError(f"{path}: not the archived {arm} checkpoint")
    check(path / "weights.pt", digest)
    return digest


def sources(model_dir, projector):
    src = LOCK["sources"]
    check(ROOT / "full-test-clean/assets/best_streaming_ctc.pt", src["acoustic"])
    check(projector, src["projector"])
    check(model_dir / "SenseVoiceSmall/tokens.json", src["sv_tokens"])
    check(model_dir / "SenseVoiceSmall/am.mvn", src["am.mvn"])
    for name, digest in src["qwen"].items():
        check(model_dir / "Qwen2.5-1.5B-Instruct" / name, digest)
    for name in ("Multitask/clean_marks.py", "Multitask/utils/wenet_compute_cer.py"):
        check(ROOT / "full-test-clean/runtime" / name, src[name])
    for split in ("dev-clean", "dev-other"):
        check(ROOT / "phase-a/data" / split / "multitask.jsonl", LOCK["references"][split])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit", type=Path, help="check the four training/dev JSONL files")
    ap.add_argument("--restore-to", type=Path, help="export hash-identical legacy files to a new directory")
    ap.add_argument("--sources", action="store_true", help="verify frozen model and scoring inputs")
    ap.add_argument("--model-dir", type=Path, default=Path("/aistor/sjtu/hpc_stor01/home/yangyi/model"))
    ap.add_argument("--projector", type=Path,
                    default=ROOT.parent.parent / "tasu-reproduction/ckpt/half_audio_finetuned/pytorch_model.bin")
    ap.add_argument("--archive", action="store_true", help="verify all six archived checkpoints")
    ap.add_argument("--phase-b", type=Path, help="verify the historical v3.1 best/ directory")
    ap.add_argument("--snapshot", nargs=2, metavar=("ARM", "DIR"), help="verify a new or archived checkpoint")
    args = ap.parse_args()
    if not any((args.audit, args.sources, args.archive, args.phase_b, args.snapshot)):
        ap.error("select at least one check")
    if args.restore_to and not args.audit:
        ap.error("--restore-to needs --audit")
    if args.restore_to:
        restore(args.audit, args.restore_to)
    elif args.audit:
        for name in MANIFESTS:
            check(args.audit / name, LOCK["manifests"][name])
    if args.sources:
        sources(args.model_dir, args.projector)
    if args.phase_b:
        for name, digest in LOCK["phase_b"].items():
            check(args.phase_b / name, digest)
    if args.archive:
        for arm, info in LOCK["snapshots"].items():
            print(arm, snapshot(arm, ROOT / info["path"], archived=True))
    if args.snapshot:
        arm, path = args.snapshot
        if arm not in LOCK["snapshots"]:
            ap.error(f"unknown checkpoint arm {arm}")
        print(arm, snapshot(arm, Path(path)))
    print("Requested verification passed.")


if __name__ == "__main__":
    main()
