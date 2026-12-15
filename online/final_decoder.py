"""Optional exact-objective scoring paths for sentence-final TASU candidates."""

import time

import torch
import torch.nn.functional as F


def _candidate_ids(tokenizer, candidates):
    eos = tokenizer.eos_token_id
    return [(tokenizer.encode(text, add_special_tokens=False) if text else []) + [eos]
            for text in candidates]


def _gather_scores(logits, targets, wait_id=None):
    """Gather raw vocabulary log probabilities before summing each sequence."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    scores = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    if wait_id is not None:
        scores[-1] = torch.logaddexp(scores[-1], log_probs[-1, wait_id])
    return scores


@torch.inference_mode()
def score_candidates_compact(llm, tokenizer, prefix_embed, candidates, device):
    """Run the same teacher forcing, omitting unused vocabulary projections."""
    ids = _candidate_ids(tokenizer, candidates)
    if not ids:
        return [], []
    wait_id = getattr(tokenizer, "tasu_wait_token_id", None)
    lengths = [len(candidate) for candidate in ids]
    prefix_length, hidden_size = prefix_embed.shape
    max_tokens = max(lengths)
    sequence_length = prefix_length + max_tokens
    embeddings = prefix_embed.new_zeros(len(ids), sequence_length, hidden_size)
    mask = torch.zeros(len(ids), sequence_length, dtype=torch.long, device=device)
    targets = [torch.tensor(candidate, dtype=torch.long, device=device) for candidate in ids]

    embeddings[:, :prefix_length] = prefix_embed
    for i, (target, length) in enumerate(zip(targets, lengths)):
        end = prefix_length + length
        embeddings[i, prefix_length:end] = llm.get_input_embeddings()(target)
        mask[i, :end] = 1

    # Position P-1 predicts the first output token. Transformers 4.49 Qwen2
    # can skip the language-model head for earlier positions via logits_to_keep.
    keep = max_tokens + 1
    result = llm(
        inputs_embeds=embeddings,
        attention_mask=mask,
        use_cache=False,
        logits_to_keep=keep,
    ).logits
    if result.size(1) == sequence_length:
        result = result[:, prefix_length - 1:]
    if result.size(1) != keep:
        raise RuntimeError(f"Unexpected number of scoring positions: {result.size(1)}")

    scores = torch.stack([
        _gather_scores(result[i, :length], target, wait_id).sum()
        for i, (target, length) in enumerate(zip(targets, lengths))
    ]).tolist()
    return scores, lengths


@torch.inference_mode()
def score_candidates_shared_prefix(llm, tokenizer, prefix_embed, candidates, device):
    """Teacher-force the candidates using one fresh shared Qwen prefix cache."""
    from transformers.cache_utils import DynamicCache

    ids = _candidate_ids(tokenizer, candidates)
    if not ids:
        return [], []
    wait_id = getattr(tokenizer, "tasu_wait_token_id", None)
    lengths = [len(candidate) for candidate in ids]
    batch_size = len(ids)
    prefix_length = prefix_embed.size(0)
    mask = torch.ones(1, prefix_length, dtype=torch.long, device=device)
    prefix = llm(
        inputs_embeds=prefix_embed.unsqueeze(0),
        attention_mask=mask,
        past_key_values=DynamicCache(),
        use_cache=True,
        logits_to_keep=1,
    )
    prefix_log_probs = F.log_softmax(prefix.logits[0, -1].float(), dim=-1)
    first_ids = torch.tensor([candidate[0] for candidate in ids], device=device)
    first_scores = prefix_log_probs.index_select(0, first_ids)
    if wait_id is not None:
        empty = torch.tensor([length == 1 for length in lengths], device=device)
        stop_score = torch.logaddexp(prefix_log_probs[tokenizer.eos_token_id], prefix_log_probs[wait_id])
        first_scores = torch.where(empty, stop_score, first_scores)

    max_suffix = max(lengths) - 1
    if not max_suffix:
        return first_scores.tolist(), lengths

    cache = prefix.past_key_values
    if not isinstance(cache, DynamicCache):
        raise RuntimeError("Shared-prefix scoring requires a Qwen DynamicCache")
    cache.batch_repeat_interleave(batch_size)
    suffix_mask = torch.zeros(batch_size, prefix_length + max_suffix, dtype=torch.long,
                              device=device)
    suffix_mask[:, :prefix_length] = 1
    suffix_ids = torch.full((batch_size, max_suffix), tokenizer.eos_token_id,
                            dtype=torch.long, device=device)
    targets = []
    for i, (candidate, length) in enumerate(zip(ids, lengths)):
        target = torch.tensor(candidate, dtype=torch.long, device=device)
        targets.append(target)
        suffix_ids[i, :length - 1] = target[:-1]
        suffix_mask[i, prefix_length:prefix_length + length - 1] = 1

    # Each suffix position predicts its following output token. Inputs exclude
    # the terminal token, while the final prediction scores the permitted stops.
    suffix = llm(
        input_ids=suffix_ids,
        attention_mask=suffix_mask,
        past_key_values=cache,
        cache_position=torch.arange(prefix_length, prefix_length + max_suffix, device=device),
        use_cache=True,
    ).logits
    scores = torch.stack([
        torch.cat((first_scores[i:i + 1], _gather_scores(suffix[i, :length - 1], target[1:], wait_id))).sum()
        if length > 1 else first_scores[i]
        for i, (target, length) in enumerate(zip(targets, lengths))
    ]).tolist()
    return scores, lengths


class CandidateScorer:
    """Select a backend, or compare one while preserving reference scores."""

    modes = ("reference", "compact", "shared-prefix", "audit-compact", "audit-shared-prefix")

    def __init__(self, reference, mode="reference", shared_prefix_fn=None):
        if mode not in self.modes:
            raise ValueError(f"Unknown candidate scoring mode {mode!r}")
        self.reference = reference
        self.mode = mode
        self.shared_prefix_fn = shared_prefix_fn
        self.last_audit = None

    def __call__(self, llm, tokenizer, prefix_embed, candidates, device):
        self.last_audit = None
        if self.mode == "reference":
            return self.reference(llm, tokenizer, prefix_embed, candidates, device)
        use_audit = self.mode.startswith("audit-")
        backend = self.mode.removeprefix("audit-")
        if backend == "compact":
            score = score_candidates_compact
        elif self.shared_prefix_fn is not None:
            score = lambda _llm, _tok, p_emb, cands, _dev: self.shared_prefix_fn(p_emb, cands)
        else:
            score = score_candidates_shared_prefix
        if not use_audit:
            return score(llm, tokenizer, prefix_embed, candidates, device)

        start = time.perf_counter()
        reference, lengths = self.reference(llm, tokenizer, prefix_embed, candidates, device)
        reference_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        alternate, alternate_lengths = score(llm, tokenizer, prefix_embed, candidates, device)
        alternate_ms = (time.perf_counter() - start) * 1000
        if alternate_lengths != lengths or len(alternate) != len(reference):
            raise RuntimeError("Candidate scorer changed candidate coverage or token lengths")
        self.last_audit = {
            "backend": backend,
            "reference_ms": reference_ms,
            "alternate_ms": alternate_ms,
            "llm_score_max_abs_delta": max(
                (abs(left - right) for left, right in zip(reference, alternate)), default=0.0
            ),
            "alternate_scores": alternate,
        }
        return reference, lengths
