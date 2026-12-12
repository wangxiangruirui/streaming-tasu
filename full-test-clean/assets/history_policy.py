"""Attention window in encoder frames. FSMN uses the layer's own padding."""

def attention_history(frames, floor):
    if not floor:
        return frames
    if isinstance(frames, int):
        return max(frames, floor)
    return frames.clamp_min(floor)
