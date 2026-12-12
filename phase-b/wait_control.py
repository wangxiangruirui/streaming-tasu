"""Optional WAIT marker backed by one independent Qwen output weight row."""

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


WAIT_TOKEN = "<|wait|>"
METADATA_FILE = "wait_control.json"
ROW_FILE = "wait_output_row.pt"
PADDED_NORM_RATIO_MIN = 0.25
PADDED_NORM_RATIO_MAX = 4.0


class WaitOutputHead(nn.Module):
    def __init__(self, base_head, wait_id, initial_row, init_diagnostics):
        super().__init__()
        self.base_head = base_head
        self.wait_id = wait_id
        # Keep optimizer state for this extra row in float32; leave the frozen
        # tied input/output embedding matrix and all other logits untouched.
        self.wait_row = nn.Parameter(initial_row)
        self.init_diagnostics = init_diagnostics

    @property
    def weight(self):
        return self.base_head.weight

    def forward(self, hidden_states):
        logits = self.base_head(hidden_states)
        row = self.wait_row[None].to(dtype=hidden_states.dtype)
        logits[..., self.wait_id] = F.linear(hidden_states, row).squeeze(-1).to(logits.dtype)
        return logits


def _initial_wait_row(weight, wait_id, eos_id):
    padded = weight[wait_id].detach().float()
    eos = weight[eos_id].detach().float()
    if not torch.isfinite(padded).all() or not torch.isfinite(eos).all():
        raise ValueError(
            "Qwen PAD or EOS output row contains nonfinite weights. Verify the base checkpoint "
            "before WAIT training; replacing one output alone cannot make the frozen head safe."
        )
    padded_norm = float(torch.linalg.vector_norm(padded).item())
    eos_norm = float(torch.linalg.vector_norm(eos).item())
    if not math.isfinite(eos_norm) or eos_norm <= 0:
        raise ValueError(f"Qwen EOS output row has invalid norm {eos_norm}; verify the base checkpoint")
    ratio = padded_norm / eos_norm
    use_padded = PADDED_NORM_RATIO_MIN <= ratio <= PADDED_NORM_RATIO_MAX
    if use_padded:
        initial = padded.clone()
    else:
        generator = torch.Generator(device="cpu").manual_seed(0x57414954)
        noise = torch.randn(eos.shape, generator=generator, dtype=torch.float32, device="cpu")
        noise *= (1e-3 * eos_norm) / torch.linalg.vector_norm(noise)
        initial = eos + noise.to(device=eos.device)
    return initial, {
        "source": "padded" if use_padded else "eos_fallback",
        "padded_norm": padded_norm if math.isfinite(padded_norm) else None,
        "eos_norm": eos_norm,
        "padded_to_eos_norm_ratio": ratio if math.isfinite(ratio) else None,
    }


def snapshot_wait_step(head, step):
    """Check the unscaled WAIT gradient and capture the pre-update row."""
    row = head.wait_row.detach()
    grad = head.wait_row.grad
    if grad is None:
        raise RuntimeError(f"WAIT output row has no gradient at optimizer step {step}; check the head attachment and optimizer")
    weight_norm = float(torch.linalg.vector_norm(row).item())
    grad_norm = float(torch.linalg.vector_norm(grad.detach()).item())
    if not math.isfinite(weight_norm) or not math.isfinite(grad_norm):
        raise RuntimeError(f"WAIT row or gradient is nonfinite at optimizer step {step}: row={weight_norm}, grad={grad_norm}")
    if step == 1 and grad_norm == 0:
        raise RuntimeError("WAIT output row has zero gradient on the first update; check the control-token loss and head backward")
    return row.clone(), weight_norm, grad_norm


def finish_wait_step(head, step, snapshot):
    """Confirm that optimizer.step() actually updated a finite WAIT row."""
    before, before_norm, grad_norm = snapshot
    after = head.wait_row.detach()
    after_norm = float(torch.linalg.vector_norm(after).item())
    delta_norm = float(torch.linalg.vector_norm(after - before).item())
    if not math.isfinite(after_norm) or not math.isfinite(delta_norm):
        raise RuntimeError(f"WAIT row became nonfinite at optimizer step {step}: grad={grad_norm}, delta={delta_norm}")
    if step == 1 and delta_norm == 0:
        raise RuntimeError("WAIT output row did not change on the first update; check optimizer membership, dtype and learning rate")
    return {"row_norm_before": before_norm, "grad_norm_before_clip": grad_norm,
            "row_norm_after": after_norm, "update_norm": delta_norm}


def attach_wait_control(model, tokenizer, expected=None):
    """Register the new spelling on a padded row, without resizing Qwen."""
    head = model.get_output_embeddings()
    previous_vocab = tokenizer.get_vocab()
    if WAIT_TOKEN in previous_vocab:
        raise ValueError(f"Reserved marker {WAIT_TOKEN!r} already exists in the tokenizer")
    tokenizer.add_special_tokens(
        {"additional_special_tokens": [WAIT_TOKEN]}, replace_additional_special_tokens=False,
    )
    wait_id = tokenizer.convert_tokens_to_ids(WAIT_TOKEN)
    eos_id = tokenizer.eos_token_id
    speech_id = tokenizer.convert_tokens_to_ids("<speech>")
    vocab_size, hidden_size = head.weight.shape
    input_rows = model.get_input_embeddings().weight.size(0)
    if (
        not isinstance(eos_id, int) or not 0 <= eos_id < min(input_rows, vocab_size)
        or wait_id in previous_vocab.values() or wait_id in (eos_id, speech_id)
        or not 0 <= wait_id < min(vocab_size, input_rows)
        or tokenizer.encode(WAIT_TOKEN, add_special_tokens=False) != [wait_id]
        or WAIT_TOKEN not in tokenizer.all_special_tokens
    ):
        raise ValueError("WAIT did not resolve to one unused padded Qwen vocabulary row")
    metadata = {
        "schema": 1,
        "wait_token": WAIT_TOKEN,
        "wait_token_id": wait_id,
        "eos_token_id": eos_id,
        "speech_token_id": speech_id,
        "model_input_vocab_size": input_rows,
        "model_output_vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "partial_terminal": "wait",
        "complete_terminal": "eos",
        "learned_output_row": ROW_FILE,
        "independent_output_row": True,
    }
    if expected is not None and metadata != expected:
        raise ValueError("WAIT checkpoint token mapping does not match the loaded base model")
    if expected is None:
        initial_row, init_diagnostics = _initial_wait_row(head.weight, wait_id, eos_id)
    else:
        # Immediately populated from the saved independent row by the loader.
        initial_row = head.weight.new_zeros((hidden_size,), dtype=torch.float32)
        init_diagnostics = None
    model.set_output_embeddings(WaitOutputHead(head, wait_id, initial_row, init_diagnostics))
    tokenizer.tasu_wait_token_id = wait_id
    return metadata


def load_wait_control(ckpt_dir: Path, model, tokenizer):
    metadata_path = ckpt_dir / METADATA_FILE
    row_path = ckpt_dir / ROW_FILE
    if not metadata_path.exists() and not row_path.exists():
        return None
    if not metadata_path.is_file() or not row_path.is_file():
        raise ValueError(f"Incomplete WAIT metadata or output row in {ckpt_dir}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    attach_wait_control(model, tokenizer, expected=metadata)
    row = torch.load(row_path, map_location="cpu", weights_only=True)
    target = model.get_output_embeddings().wait_row
    if row.dtype != torch.float32 or row.shape != target.shape or not torch.isfinite(row).all():
        raise ValueError(f"Invalid learned WAIT output row in {row_path}")
    with torch.no_grad():
        target.copy_(row.to(device=target.device))
    return metadata


def save_wait_control(ckpt_dir: Path, model, metadata):
    head = model.get_output_embeddings()
    if not isinstance(head, WaitOutputHead) or head.wait_id != metadata["wait_token_id"]:
        raise ValueError("WAIT checkpoint is missing its learned output row")
    row_tmp = ckpt_dir / (ROW_FILE + ".tmp")
    row = head.wait_row.detach().cpu()
    if not torch.isfinite(row).all():
        raise ValueError("Cannot save a nonfinite learned WAIT output row")
    torch.save(row, row_tmp)
    row_tmp.replace(ckpt_dir / ROW_FILE)
    meta_tmp = ckpt_dir / (METADATA_FILE + ".tmp")
    meta_tmp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta_tmp.replace(ckpt_dir / METADATA_FILE)


def generation_terminators(eos_id, wait_id):
    return eos_id if wait_id is None else [eos_id, wait_id]


def observed_terminator(sequence, eos_id, wait_id):
    return next((int(token) for token in sequence if token == eos_id or token == wait_id), None)
