#!/usr/bin/env python3
"""4-NPU sharded evaluator for Phase B (compressed-blank PSD + trained Projector + Qwen LoRA) with optional CTC-LLM rescoring."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
import torch_npu
from peft import PeftModel
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

STREAM_ROOT = Path(__file__).resolve().parents[1]
FULL_TC = STREAM_ROOT / "full-test-clean"
ASSETS = FULL_TC / "assets"
MULTITASK = FULL_TC / "runtime/Multitask"
PHASE_A = STREAM_ROOT / "phase-a"
PHASE_B = STREAM_ROOT / "phase-b"
SV_DIR = Path("/aistor/sjtu/hpc_stor01/home/yangyi/model/SenseVoiceSmall")
LLM_DIR = Path("/aistor/sjtu/hpc_stor01/home/yangyi/model/Qwen2.5-1.5B-Instruct")

os.environ.setdefault("TASU_STREAM_WORK", str(FULL_TC))
sys.path.insert(0, str(ASSETS))
sys.path.insert(0, str(FULL_TC / "driver"))
sys.path.insert(0, str(MULTITASK))
sys.path.insert(0, str(PHASE_A))
sys.path.insert(0, str(PHASE_B))

from tasu_v31_acoustic import CHUNK, StreamingFeatureExtractor, features_for_stream, load_acoustic, read_pcm
from blank_psd import psd_with_compressed_blank
from wait_control import generation_terminators, load_wait_control, observed_terminator
from eval_streaming import (
    ASR_PROMPT_TEXT,
    PROMPT_TEMPLATE,
    PerSampleBudgetAndLoopProcessor,
    build_prompt_merged_embeds,
    ctc_prefix_beam_search,
    normalize_for_sv,
    score_candidates_llm,
    tail_trim_candidate,
)


def load_phase_b_model(ckpt_dir: Path, device: torch.device, attn_implementation: str = "eager"):
    from aispeech_asr_config import ModelConfig
    from model.projector import EncoderProjectorLinearSiLU

    tokenizer = AutoTokenizer.from_pretrained(str(LLM_DIR))
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.add_special_tokens({"additional_special_tokens": ["<speech>"]})
    tokenizer.default_ignore_token = -100
    tokenizer.default_speech_token = tokenizer.convert_tokens_to_ids("<speech>")

    llm = AutoModelForCausalLM.from_pretrained(
        str(LLM_DIR),
        attn_implementation=attn_implementation,
        torch_dtype=torch.bfloat16,
    )
    llm = PeftModel.from_pretrained(llm, str(ckpt_dir / "lora"))
    llm = llm.merge_and_unload()
    load_wait_control(ckpt_dir, llm, tokenizer)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad = False

    mcfg = ModelConfig(
        llm_name="Qwen2.5-1.5B-Instruct", llm_path=str(LLM_DIR), llm_dim=1536,
        encoder_name="sensevoice", encoder_path=str(SV_DIR), encoder_dim=25055,
        encoder_projector="linear-silu", encoder_projector_ds_rate=1,
    )
    projector = EncoderProjectorLinearSiLU(mcfg)
    if attn_implementation == "eager":
        from utils.npu_flash_attn import patch_npu_flash_attn
        patch_npu_flash_attn()
    projector.load_state_dict(torch.load(str(ckpt_dir / "projector.pt"), map_location="cpu"), strict=True)
    projector.eval()
    for p in projector.parameters():
        p.requires_grad = False

    llm.to(device)
    projector.to(device)
    return llm, projector, tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", type=str, default="npu:0")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--num-return-sequences", type=int, default=4)
    ap.add_argument("--length-penalty", type=float, default=0.5)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--min-blank-run", type=int, default=3)
    ap.add_argument("--budget-alpha", type=float, default=0.0)
    ap.add_argument("--budget-beta", type=float, default=12.0)
    ap.add_argument("--loop-guard", action="store_true")
    ap.add_argument("--dump-candidates", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev_idx = int(args.device.split(":")[1]) if ":" in args.device else 0
    torch.npu.set_device(dev_idx)
    device = torch.device(args.device)

    all_rows = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    shard_rows = [r for idx, r in enumerate(all_rows) if idx % args.num_shards == args.shard_id]

    frontend = StreamingFeatureExtractor(str(SV_DIR / "am.mvn"), dither=0.0)
    tokens = json.loads((SV_DIR / "tokens.json").read_text(encoding="utf-8"))
    tok2id = {tok: idx for idx, tok in enumerate(tokens)}
    sv_sp = spm.SentencePieceProcessor(model_file=str(SV_DIR / "chn_jpn_yue_eng_ko_spectok.bpe.model"))

    def decode_sv_ids(frame_ids):
        return sv_sp.decode([tokens[v] for i, v in enumerate(frame_ids) if v not in (0, 1, 2) and (i == 0 or v != frame_ids[i - 1])])

    def decode_sv_seq(seq_ids):
        return sv_sp.decode([tokens[v] for v in seq_ids if v not in (0, 1, 2)])

    def encode_sv_text(text: str):
        norm = normalize_for_sv(text)
        if not norm:
            return []
        return [tok2id[p] for p in sv_sp.encode_as_pieces(norm) if p in tok2id and tok2id[p] not in (0, 1, 2)]

    def score_ctc_cpu(log_probs_cpu: torch.Tensor, valid_T: int, text: str):
        ids = encode_sv_text(text)
        if not ids:
            return float(log_probs_cpu[:valid_T, 0].sum().item()), 0
        if len(ids) > valid_T:
            return float("-inf"), len(ids)
        loss = F.ctc_loss(
            log_probs_cpu[:valid_T].unsqueeze(1),
            torch.tensor(ids, dtype=torch.long),
            torch.tensor([valid_T]), torch.tensor([len(ids)]),
            blank=0, reduction="sum", zero_infinity=False,
        )
        val = float(-loss.item())
        return (val if torch.isfinite(loss) else float("-inf")), len(ids)

    sv_model = load_acoustic(SV_DIR, device)
    llm, projector, tokenizer = load_phase_b_model(args.ckpt_dir, device)
    wait_id = getattr(tokenizer, "tasu_wait_token_id", None)
    terminators = generation_terminators(tokenizer.eos_token_id, wait_id)

    prompt_str = PROMPT_TEMPLATE.format(ASR_PROMPT_TEXT)
    prompt_ids = torch.tensor(tokenizer.encode(prompt_str), dtype=torch.long)

    feat_items = []
    for orig_idx, r in enumerate(shard_rows):
        feats, valid = features_for_stream(frontend, read_pcm(r["path"]), add_tail=False)
        feat_items.append((valid, orig_idx, r, feats))
    feat_items.sort(key=lambda x: x[0])

    preds_map, ctc_map, cands_map = {}, {}, {}
    n_return = min(args.num_return_sequences, args.num_beams)

    with torch.inference_mode():
        for bstart in range(0, len(feat_items), args.batch_size):
            chunk = feat_items[bstart : bstart + args.batch_size]
            valids = [x[0] for x in chunk]
            rows_b = [x[2] for x in chunk]
            feats_b = [x[3] for x in chunk]
            B = len(chunk)

            lengths = torch.tensor([len(f) for f in feats_b])
            bl = pad_sequence(
                [torch.tensor([min(CHUNK, len(f) - s) for s in range(0, len(f), CHUNK)]) for f in feats_b],
                batch_first=True,
            )
            sv_out = sv_model.forward_reference(pad_sequence(feats_b, batch_first=True).to(device), lengths, bl, torch.full_like(lengths, CHUNK))
            log_probs_gpu = F.log_softmax(sv_out.ctc_logits.float(), dim=-1)
            probs_gpu = log_probs_gpu.exp()
            ids_batch = probs_gpu.argmax(dim=-1).cpu().tolist()
            log_probs_cpu = log_probs_gpu.cpu()

            ctc_greedys = [decode_sv_ids(ids_batch[i][: valids[i]]).strip() for i in range(B)]
            psd_outs, psd_lens = psd_with_compressed_blank(
                probs_gpu, torch.tensor(valids, dtype=torch.long, device=device),
                blank_id=0, blank_threshold=0.90, min_blank_run=args.min_blank_run, keep_trailing_blank=True,
            )
            proj_outs = projector(psd_outs.float())
            inputs_embeds, attn_mask, prefix_seqs = build_prompt_merged_embeds(
                proj_outs, psd_lens, prompt_ids, tokenizer.default_speech_token, llm.get_input_embeddings()
            )

            budgets = None
            max_new = args.max_new_tokens
            if args.budget_alpha > 0:
                budgets = [
                    min(args.max_new_tokens, max(12, int(math.ceil(args.budget_alpha * len(tokenizer.encode(ctc_greedys[i], add_special_tokens=False)) + args.budget_beta))))
                    for i in range(B)
                ]
                max_new = max(budgets) + 2

            lp_list = LogitsProcessorList()
            if budgets is not None or args.loop_guard:
                lp_list.append(PerSampleBudgetAndLoopProcessor(
                    budgets, args.num_beams, tokenizer.eos_token_id, args.loop_guard, wait_token_id=wait_id,
                ))

            gen_kwargs = dict(
                inputs_embeds=inputs_embeds, attention_mask=attn_mask,
                max_new_tokens=max_new, num_beams=args.num_beams, num_return_sequences=n_return,
                do_sample=False, min_length=0, length_penalty=args.length_penalty,
                bos_token_id=tokenizer.bos_token_id, eos_token_id=terminators, pad_token_id=tokenizer.pad_token_id,
                return_dict_in_generate=True, output_scores=True,
            )
            if len(lp_list) > 0:
                gen_kwargs["logits_processor"] = lp_list

            gen_out = llm.generate(**gen_kwargs)
            decoded_all = tokenizer.batch_decode(gen_out.sequences, add_special_tokens=False, skip_special_tokens=True)
            # Transformers beam finalization writes the first EOS ID for either
            # terminal. The returned ID is the actual marker only in greedy mode.
            greedy_wait_diagnostics = wait_id is not None and args.num_beams == 1 and args.dump_candidates
            output_ids = gen_out.sequences.tolist() if greedy_wait_diagnostics else None

            for i in range(B):
                uid = rows_b[i]["key"]
                ctc_map[uid] = ctc_greedys[i]
                q_beams = [decoded_all[i * n_return + k].replace("\n", " ").strip() for k in range(n_return)]
                preds_map[uid] = q_beams[0]

                if args.dump_candidates:
                    pool, seen = [], set()
                    def add_cand(txt, src):
                        t = " ".join(txt.replace("\n", " ").split())
                        if t not in seen:
                            seen.add(t)
                            pool.append({"text": t, "source": src})
                    for k, qt in enumerate(q_beams):
                        add_cand(qt, f"qwen_beam_{k}")
                    add_cand(ctc_greedys[i], "ctc_greedy")
                    cb = ctc_prefix_beam_search(log_probs_cpu[i, : valids[i]].numpy(), beam_size=10, top_k=15, blank_id=0)
                    for k, (seq_ids, _) in enumerate(cb[:2]):
                        add_cand(decode_sv_seq(seq_ids), f"ctc_beam_{k}")
                    for k, qt in enumerate(q_beams):
                        tr = tail_trim_candidate(qt, ctc_greedys[i])
                        if tr:
                            add_cand(tr, f"qwen_trimmed_{k}")

                    llm_lps, llm_lens = score_candidates_llm(llm, tokenizer, prefix_seqs[i], [c["text"] for c in pool], device)
                    for c, llp, llen in zip(pool, llm_lps, llm_lens):
                        clp, clen = score_ctc_cpu(log_probs_cpu[i], valids[i], c["text"])
                        c.update({"ctc_logp": clp, "ctc_len": clen, "llm_logp": llp, "llm_len": llen, "words": len(c["text"].split())})
                    cands_map[uid] = {"key": uid, "frames": valids[i], "ctc_greedy": ctc_greedys[i], "candidates": pool}
                    if output_ids is not None:
                        cands_map[uid]["qwen_top_terminator_id"] = observed_terminator(
                            output_ids[i * n_return], tokenizer.eos_token_id, wait_id,
                        )

    suf = f".shard{args.shard_id}" if args.num_shards > 1 else ""
    with (args.out_dir / f"hyp_pred{suf}").open("w", encoding="utf-8", newline="\n") as fp, \
         (args.out_dir / f"hyp_ctc{suf}").open("w", encoding="utf-8", newline="\n") as fc:
        for r in shard_rows:
            fp.write(f"{r['key']}\t{preds_map[r['key']]}\n")
            fc.write(f"{r['key']}\t{ctc_map[r['key']]}\n")
    if args.dump_candidates:
        with (args.out_dir / f"candidates{suf}.jsonl").open("w", encoding="utf-8", newline="\n") as fcand:
            for r in shard_rows:
                fcand.write(json.dumps(cands_map[r["key"]], ensure_ascii=False) + "\n")
    print(f"[phase-b eval shard {args.shard_id}] DONE {len(shard_rows)} utts in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
