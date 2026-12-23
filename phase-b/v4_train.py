"""Token-normalized DDP updates and atomic optimizer-boundary snapshots."""
import json
import math
import random
import time
from functools import partial
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from v4_data import IndexedManifest, make_plan, sha256
from v4_model import PROTOCOL

DEFAULT_LR = {"projector": 5e-5, "lora": 1e-4, "control": 1e-4}


def sampler(n, seed, epoch, rank, world):
    order = list(range(n))
    random.Random(seed + epoch).shuffle(order)
    # Same number of forward/backward calls on each rank. Report the repeated rows.
    pad = -n % world
    return (order + [order[i % n] for i in range(pad)])[rank::world], pad


def optimizer_for(model, steps, warmup, lr_map=None):
    lr = dict(DEFAULT_LR, **(lr_map or {}))
    groups = [{"name": k, "params": ps, "lr": lr[k]} for k, ps in model.groups().items()]
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-6, weight_decay=.01, foreach=False)

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        x = min(1., (step - warmup) / max(1, steps - warmup - 1))
        return .05 + .475 * (1 + math.cos(math.pi * x))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def normalize_gradients(model, global_tokens, world):
    if global_tokens < 1:
        raise ValueError("empty optimizer update")
    for n, p in model.trainable().items():
        if p.grad is None:
            raise RuntimeError(f"disconnected parameter {n}")
        # DDP averages gradients across ranks. Each microbatch contributed an unnormalized sum.
        p.grad.mul_(world / global_tokens)
    return float(torch.nn.utils.clip_grad_norm_(model.trainable().values(), 1.,
                                               error_if_nonfinite=True, foreach=False))


def rng_state(device):
    return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(),
                device=None if device.type == "cpu" else getattr(torch, device.type).get_rng_state(device))


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if device.type != "cpu":
        getattr(torch, device.type).set_rng_state(state["device"], device)


def barrier(world):
    if world > 1:
        dist.barrier()


def save_snapshot(parent, raw, optimizer, scheduler, info, progress, rank, world):
    step = progress["step"]
    dest = Path(parent) / f"step-{step:08d}"
    tmp = dest.with_name("." + dest.name + ".partial")
    if rank == 0:
        if dest.exists():
            raise FileExistsError(dest)
        tmp.mkdir(parents=True, exist_ok=False)
    barrier(world)
    torch.save(rng_state(raw.device), tmp / f"rng-{rank}.pt")
    if rank == 0:
        torch.save({k: p.detach().cpu() for k, p in raw.trainable().items()}, tmp / "weights.pt")
        torch.save(dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()), tmp / "state.pt")
    barrier(world)
    if rank == 0:
        files = {p.name: sha256(p) for p in tmp.glob("*.pt")}
        meta = dict(info, progress=progress, mapping=raw.mapping, files=files, protocol=PROTOCOL)
        (tmp / "snapshot.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")
        tmp.rename(dest)
        print(f"SNAPSHOT {dest}", flush=True)
    barrier(world)
    return dest


def _identity_matches(saved: dict, current: dict, *, allow_legacy_no_qwen_weights: bool = False) -> bool:
    if saved == current:
        return True
    if (allow_legacy_no_qwen_weights
            and isinstance(saved, dict) and isinstance(current, dict)
            and "qwen_weight_files" not in saved and "qwen_weight_files" in current):
        return saved == {k: v for k, v in current.items() if k != "qwen_weight_files"}
    return False


def load_snapshot(path, raw, identity, *, training=None):
    path = Path(path)
    meta = json.loads((path / "snapshot.json").read_text(encoding="utf8"))
    if (meta["protocol"] != PROTOCOL or meta["mapping"] != raw.mapping
            or not _identity_matches(meta["identity"], identity, allow_legacy_no_qwen_weights=(training is None))
            or not meta["run_id"]):
        raise ValueError("protocol, initialization or control mapping mismatch")
    def verify(name):
        if meta["files"].get(name) != sha256(path / name):
            raise ValueError(f"snapshot checksum mismatch {name}")
    if training:
        info, optimizer, scheduler, rank = training
        # Snapshots predating delayed targets used the original word ends.
        meta.setdefault("mfa_delay_ms", 0)
        if any(meta.get(k) != v for k, v in info.items()):
            raise ValueError("not a continuation of this run, configuration or source manifest")
        for name in ["state.pt"] + [f"rng-{i}.pt" for i in range(info["world"])]:
            verify(name)
    verify("weights.pt")
    raw.restore(torch.load(path / "weights.pt", map_location="cpu", weights_only=True))
    if training:
        state = torch.load(path / "state.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scheduler.last_epoch != meta["progress"]["step"]:
            raise ValueError("scheduler/update mismatch")
        # Only local, checked snapshots from this run contain the Python and NumPy RNG tuples.
        restore_rng(torch.load(path / f"rng-{rank}.pt", map_location="cpu", weights_only=False), raw.device)
    return meta


def make_batch(rows, raw, frontend, encoder, *, mfa_delay_ms=0):
    from tasu_v31_acoustic import read_pcm, reference_batch
    items = [(r["key"], read_pcm(r["path"])) for r in rows]
    audio = reference_batch(frontend, encoder, raw.device, items)
    batch = []
    for row, (_, wave), blocks in zip(rows, items, audio, strict=True):
        plan = make_plan(row, raw.tokenizer, [b.frame_count for b in blocks], len(wave),
                         mfa_delay_ms=mfa_delay_ms)
        if any(b.ready_sample != p.ready_sample or b.core_end_sample != p.core_end_sample
               for b, p in zip(blocks, plan.block_plans, strict=True)):
            raise RuntimeError(f"plan mismatch {plan.id}")
        batch.append(([b.compressed_probs for b in blocks], [b.delta_ids for b in plan.block_plans]))
    return batch


def train(args, raw, frontend, encoder, work, identity, rank, world, *,
          batch_builder=make_batch, on_resume_verified=None):
    if encoder is not None:
        mod = getattr(encoder, "model", encoder)
        if mod.training or any(p.requires_grad for p in mod.parameters()):
            raise RuntimeError("acoustic encoder must remain frozen in eval mode")
    data = IndexedManifest(args.manifest)
    if not len(data):
        raise ValueError("no training data")
    if args.warmup < 0 or args.interval < 1 or args.batch_size < 1 or args.accum < 1 or args.epochs < 1:
        raise ValueError("invalid training schedule arguments")
    per_rank = math.ceil(len(data) / world)
    window = args.batch_size * args.accum
    total = args.epochs * math.ceil(per_rank / window)
    if args.warmup >= total:
        raise ValueError(f"short run has {total} updates, reduce --warmup")
    lr_map = {
        "projector": float(getattr(args, "lr_projector", DEFAULT_LR["projector"])),
        "lora": float(getattr(args, "lr_lora", DEFAULT_LR["lora"])),
        "control": float(getattr(args, "lr_control", DEFAULT_LR["control"])),
    }
    info = dict(identity=identity, run_id=args.run_id, manifest=sha256(Path(args.manifest)), world=world,
                batch=args.batch_size, accum=args.accum, seed=args.seed, steps=total, epochs=args.epochs,
                warmup=args.warmup, experiment=raw.experiment, lr=lr_map)
    delay = getattr(args, "mfa_delay_ms", 0)
    # Include zero as well to reject resuming a delayed run with the default.
    info["mfa_delay_ms"] = delay
    if delay:
        batch_builder = partial(batch_builder, mfa_delay_ms=delay)
    optimizer, scheduler = optimizer_for(raw, total, args.warmup, lr_map)
    raw.train()
    network = DDP(raw, device_ids=[raw.device.index], broadcast_buffers=False) if world > 1 else raw
    progress = dict(epoch=0, offset=0, step=0, sentences=0, tokens=0, samples=0)
    work = Path(work)
    if args.resume:
        resume_path = Path(args.resume)
        if resume_path.resolve().parent != (work / "checkpoints").resolve():
            raise ValueError("resume only from the same run directory")
        meta = load_snapshot(resume_path, raw, identity,
                             training=(info, optimizer, scheduler, rank))
        progress = meta["progress"]
    if args.stop_after and args.stop_after <= progress["step"]:
        raise ValueError("--stop-after must exceed the restored update")
    if progress["step"] >= total:
        raise ValueError("already completed this run")
    if args.resume and on_resume_verified is not None and rank == 0:
        on_resume_verified(meta)
    checkpoints = work / "checkpoints"
    trainable = raw.trainable()
    frozen = {k: v._version for k, v in raw.named_parameters() if not v.requires_grad}
    dest = None
    for epoch in range(progress["epoch"], args.epochs):
        order, padding = sampler(len(data), args.seed, epoch, rank, world)
        for offset in range(progress["offset"], per_rank, window):
            t0 = time.perf_counter()
            indices = order[offset:offset+window]
            optimizer.zero_grad(set_to_none=True)
            stats = torch.zeros(6, dtype=torch.float32, device=raw.device)
            samples = 0
            for i in range(0, len(indices), args.batch_size):
                rows = [data[j] for j in indices[i:i+args.batch_size]]
                samples += sum(r["num_samples"] for r in rows)
                batch = batch_builder(rows, raw, frontend, encoder)
                last = i + args.batch_size >= len(indices)
                with (network.no_sync() if not last and world > 1 else torch.enable_grad()):
                    loss, counts = network(batch)
                    loss.backward()
                stats.add_(counts.float())
            meta_counts = torch.tensor([len(indices), samples], dtype=torch.int64, device=raw.device)
            if world > 1:
                dist.all_reduce(stats)
                dist.all_reduce(meta_counts)
            values = stats.tolist()
            step_sentences, step_samples = meta_counts.tolist()
            tokens = int(sum(values[3:6]))
            norm = normalize_gradients(raw, tokens, world)
            rates = scheduler.get_last_lr()
            check_update = progress["step"] in (0, 1)
            changes = {}
            if check_update:
                before = {k: p.detach().clone() for k, p in trainable.items()}
            optimizer.step()
            scheduler.step()
            if check_update:
                for name, params in raw.groups().items():
                    keys = {id(p) for p in params}
                    delta = torch.stack([(p.detach() - before[k]).float().norm()
                                         for k, p in trainable.items() if id(p) in keys])
                    changes[name] = float(delta.norm())
                    if not math.isfinite(changes[name]) or changes[name] <= 0:
                        raise RuntimeError(f"{name} did not update at step {progress['step']}")
                for k, p in trainable.items():
                    if (k.startswith("control.") or k.endswith(".wait_row")) and torch.equal(p, before[k]):
                        raise RuntimeError(f"no control update {k} at step {progress['step']}")
                if progress["step"] == 1:
                    lora_a_delta = [float((p.detach() - before[k]).float().norm())
                                    for k, p in trainable.items() if "lora_A" in k]
                    if lora_a_delta and max(lora_a_delta) <= 0:
                        raise RuntimeError("lora_A did not update by step 1")
                del before
                if any(p._version != frozen[n] for n, p in raw.named_parameters() if n in frozen):
                    raise RuntimeError("frozen weight changed")
            step = progress["step"] + 1
            done = offset + len(indices) == per_rank
            progress.update(step=step, epoch=epoch + int(done), offset=0 if done else offset + len(indices),
                            tokens=progress["tokens"] + tokens, sentences=progress["sentences"] + step_sentences,
                            samples=progress["samples"] + step_samples)
            if rank == 0:
                summary = dict(progress, loss=sum(values[:3])/tokens, grad_norm=norm, lr=rates,
                               epoch_padding=padding, updates=changes, seconds=time.perf_counter()-t0,
                               audio_hours=progress["samples"]/57600000, target_counts=values[3:6],
                               losses={k: values[i]/values[i+3] if values[i+3] else None
                                       for i, k in enumerate(("text", "wait", "eos"))})
                if raw.device.type == "npu":
                    summary["peak_bytes"] = torch.npu.max_memory_allocated()
                with (work / "updates.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(summary, allow_nan=False) + "\n")
                if check_update or step % 20 == 0 or done or step == args.stop_after:
                    print(json.dumps(summary), flush=True)
            if done or step % args.interval == 0 or step == args.stop_after:
                dest = save_snapshot(checkpoints, raw, optimizer, scheduler, info, progress, rank, world)
                if args.check_reload:
                    with torch.no_grad():
                        raw.eval()
                        def scores():
                            x = raw.examples(batch[:1])[0]
                            return raw.llm(inputs_embeds=x.inputs_embeds[None], use_cache=False).logits[0, -2].float()
                        saved = scores()
                        for p in trainable.values():
                            p.zero_()
                        load_snapshot(dest, raw, identity, training=(info, optimizer, scheduler, rank))
                        torch.testing.assert_close(scores(), saved, rtol=0, atol=0)
                        raw.train()
                        if rank == 0:
                            print("RELOAD_OK", step, flush=True)
            if step == args.stop_after:
                data.close()
                return dest
    data.close()
    return dest
