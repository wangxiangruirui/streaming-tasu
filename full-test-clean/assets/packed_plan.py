import torch
from history_policy import attention_history


def build_plan(lengths, blocks, tiers, right_context, left, padded_time, device, history_floor_frames=0):
    """Indices into [num_real_blocks, max_work] flattened in row-major order.

    Each block owns a distinct copy of its preview. History indices refer
    exclusively to the owner of a committed frame. -1 denotes a masked slot.
    """
    work_width = max(tiers) + right_context
    history_width = attention_history(3 * max(tiers), history_floor_frames)
    source, keys, conv = [], [], []
    output = [[-1] * padded_time for _ in lengths]
    for b, (length, row, tier) in enumerate(zip(lengths, blocks, tiers)):
        sizes = [n for n in row if n]
        if (tier <= 0 or sum(sizes) != length or length > padded_time
                or any(n != tier for n in sizes[:-1])
                or (sizes and not 0 < sizes[-1] <= tier)):
            raise ValueError("expected full nominal commit blocks followed by one optional tail")
        start = 0
        for size in sizes:
            count = min(size + right_context, length - start)
            base = len(source) * work_width
            local = list(range(base, base + count))
            history = output[b][max(0, start - attention_history(3 * tier, history_floor_frames)):start]
            previous = output[b][max(0, start - left):start]
            source.append([b * padded_time + start + j for j in range(count)]
                          + [-1] * (work_width - count))
            # Right-align the history in its slot, leave out all preview copies.
            keys.append([-1] * (history_width - len(history)) + history
                        + local + [-1] * (work_width - count))
            conv.append([-1] * (left - len(previous)) + previous
                        + local + [-1] * (work_width - count))
            output[b][start:start + size] = local[:size]
            start += size
    return {name: torch.tensor(rows, device=device, dtype=torch.long)
            for name, rows in (("source", source), ("keys", keys),
                               ("conv", conv), ("output", output))}
