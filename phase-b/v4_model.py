"""Shared teacher-forcing and incremental input protocol for V4-MFA, FULL and OFF."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from wait_control import WaitOutputHead, attach_wait_control

PROTOCOL = "interleave-v1"
V4 = "V4-MFA"
FULL = "FULL"
OFF = "OFF"
HEADER = ("<|im_start|>user\n请将连续输入的语音转写成英文。每次只输出新听清的完整单词，"
          "保留自然的词间空格。没有新词时等待。<|im_end|>\n<|im_start|>assistant\n")
BEFORE = "<|im_start|>user\n请识别语音并转写为英文,只生成转写结果:"
AFTER = "<|im_end|>\n<|im_start|>assistant\n"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj"]
IGNORE = -100
PROJECTOR_SHAPES = {
    "norm.weight": (25055,),
    "norm.bias": (25055,),
    "ffn.0.weight": (2048, 25055),
    "ffn.0.bias": (2048,),
    "ffn.2.weight": (1536, 2048),
    "ffn.2.bias": (1536,),
}
FORBIDDEN_INIT_MARKERS = ("run_blank", "trainer_state.pt", "projector.pt", "adapter_model")


@dataclass
class PackedExample:
    inputs_embeds: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    block_offsets: list
    target_counts: dict
    kinds: list


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def verify_public_init_paths(qwen_dir, projector_file):
    """Refuse Phase B trained checkpoints, LoRA adapters, or merged Phase B models."""
    qwen_path = Path(qwen_dir).resolve()
    proj_path = Path(projector_file).resolve()
    for p in (qwen_path, proj_path):
        low = str(p).lower()
        if any(marker in low for marker in FORBIDDEN_INIT_MARKERS):
            raise ValueError(f"Phase B artifact forbidden as v4 initialization: {p}")
    if (qwen_path / "adapter_config.json").exists() or (qwen_path / "wait_control.json").exists():
        raise ValueError(f"Refusing adapted Qwen directory as base initialization: {qwen_path}")
    if not proj_path.is_file():
        raise FileNotFoundError(f"Missing public projector checkpoint: {proj_path}")
    if not (qwen_path / "config.json").is_file():
        raise FileNotFoundError(f"Missing base Qwen config.json: {qwen_path}")


def add_control(llm, tokenizer):
    base = llm.get_base_model() if hasattr(llm, "get_base_model") else llm
    meta = attach_wait_control(base, tokenizer)
    wait_id = meta["wait_token_id"]
    if wait_id in (tokenizer.pad_token_id, tokenizer.bos_token_id):
        raise ValueError("WAIT collides with a reserved row")
    head = base.get_output_embeddings()
    with torch.no_grad():
        head.wait_row.copy_(head.weight[tokenizer.eos_token_id].float())
    head.init_diagnostics = {"source": "eos"}
    meta.update(independent_input=True, init="eos", tied_base=bool(base.config.tie_word_embeddings))
    return meta


class Interleaved(nn.Module):
    def __init__(self, llm, projector, tokenizer, experiment=V4):
        super().__init__()
        if experiment not in (V4, FULL, OFF):
            raise ValueError(experiment)
        self.llm, self.projector, self.tokenizer = llm, projector, tokenizer
        self.experiment, self.eos_id = experiment, tokenizer.eos_token_id
        self.control = nn.ParameterDict()
        self.wait_id = None
        self.mapping = {"eos_token_id": self.eos_id}
        if experiment == V4:
            self.mapping = add_control(llm, tokenizer)
            self.wait_id = self.mapping["wait_token_id"]
            weight = llm.get_input_embeddings().weight.detach()
            self.control["wait"] = nn.Parameter(weight[self.eos_id].float().clone())
            norm = weight[:1024].float().norm(dim=-1).median()
            for name, text in (("chunk_end", "本块结束"), ("audio_end", "音频结束")):
                vector = weight[encode(tokenizer, text)].float().mean(0)
                self.control[name] = nn.Parameter(F.normalize(vector, dim=0) * norm)
        header_text = HEADER if experiment == V4 else BEFORE
        after_text = "" if experiment == V4 else AFTER
        self.header_ids = encode(tokenizer, header_text)
        self.after_ids = encode(tokenizer, after_text) if after_text else []
        self.mapping.update(
            header_ids=self.header_ids,
            after_ids=self.after_ids,
            header_sha256=hashlib.sha256((header_text + after_text).encode("utf-8")).hexdigest(),
            experiment=experiment,
            protocol=PROTOCOL,
            tokenizer=type(tokenizer).__name__,
        )

    @property
    def device(self):
        return self.llm.get_input_embeddings().weight.device

    @property
    def dtype(self):
        return self.llm.get_input_embeddings().weight.dtype

    def embed(self, ids):
        return self.llm.get_input_embeddings()(torch.as_tensor(ids, device=self.device, dtype=torch.long))

    def prompt(self):
        return self.embed(self.header_ids)

    def after_prompt(self):
        return self.embed(self.after_ids)

    def boundary(self, kind):
        return self.control[kind][None].to(self.dtype)

    def project(self, probs):
        x = probs.to(device=self.device, dtype=torch.float32)[None]
        if self.device.type in ("npu", "cuda"):
            with torch.amp.autocast(self.device.type, enabled=False):
                out = self.projector(x)
        else:
            out = self.projector(x)
        return out[0].to(self.dtype)

    def control_diagnostics(self):
        if self.experiment != V4:
            return {}
        base = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
        head = base.get_output_embeddings()
        eos_in = base.get_input_embeddings().weight[self.eos_id].detach().float()
        eos_out = head.weight[self.eos_id].detach().float()
        wait_in = self.control["wait"].detach().float()
        wait_out = head.wait_row.detach().float()
        return {
            "wait_input_norm": float(wait_in.norm()),
            "wait_output_norm": float(wait_out.norm()),
            "chunk_end_norm": float(self.control["chunk_end"].detach().float().norm()),
            "audio_end_norm": float(self.control["audio_end"].detach().float().norm()),
            "wait_eos_input_cos": float(F.cosine_similarity(wait_in, eos_in, dim=0)),
            "wait_eos_output_cos": float(F.cosine_similarity(wait_out, eos_out, dim=0)),
        }

    def merge_lora(self):
        """Merge LoRA into base Qwen weights for FastQwenEngine while preserving WaitOutputHead."""
        if hasattr(self.llm, "merge_and_unload"):
            self.llm = self.llm.merge_and_unload()
        if self.experiment == V4:
            head = self.llm.get_output_embeddings()
            if not isinstance(head, WaitOutputHead) or head.wait_id != self.wait_id:
                raise RuntimeError("WaitOutputHead lost or mismatched after merging LoRA")
        self.eval()
        return self

    def pack(self, projected, groups):
        if not projected or len(projected) != len(groups):
            raise ValueError("audio/label block mismatch")
        parts, labels, offsets, kinds = [], [], [], []
        def put(kind, x, targets=None):
            if x.ndim != 2 or len(x) == 0 or (targets is not None and len(targets) != len(x)):
                raise ValueError(f"bad {kind} rows")
            parts.append(x)
            labels.extend([IGNORE] * len(x) if targets is None else targets)
            kinds.extend([kind] * len(x))

        put("header", self.prompt())
        flat = [i for g in groups for i in g]
        forbidden = set(self.tokenizer.all_special_ids)
        if self.wait_id is not None:
            forbidden.add(self.wait_id)
        if set(flat).intersection(forbidden):
            raise ValueError("control token inside transcript")
        tokens = self.embed(flat + [self.eos_id])
        p = 0
        for rows, ids in zip(projected, groups, strict=True):
            start = len(labels)
            put("audio", rows)
            if self.experiment == V4:
                put("chunk_end", self.boundary("chunk_end"))
                if ids:
                    put("text", tokens[p:p+len(ids)], ids)
                p += len(ids)
                put("wait", self.boundary("wait"), [self.wait_id])
            offsets.append((start, len(labels)))
        if self.experiment == V4:
            put("audio_end", self.boundary("audio_end"))
        else:
            put("assistant", self.after_prompt())
            if flat:
                put("text", tokens[:-1], flat)
        put("eos", tokens[-1:], [self.eos_id])
        counts = {"text": len(flat), "wait": len(groups) if self.experiment == V4 else 0, "eos": 1}
        if sum(counts.values()) != sum(t != IGNORE for t in labels):
            raise RuntimeError("missing target")
        if len(labels) > self.llm.config.max_position_embeddings:
            raise ValueError("training sequence exceeds Qwen context")
        return PackedExample(torch.cat(parts), torch.tensor(labels, device=self.device),
                             torch.ones(len(labels), dtype=torch.long, device=self.device),
                             torch.arange(len(labels), device=self.device), offsets, counts, kinds)

    def examples(self, batch):
        sizes = [len(p) for blocks, _ in batch for p in blocks]
        rows = self.project(torch.cat([p for blocks, _ in batch for p in blocks]))
        it = iter(rows.split(sizes))
        return [self.pack([next(it) for _ in blocks], groups) for blocks, groups in batch]

    def forward(self, batch):
        examples = self.examples(batch)
        def pad(field, fill=0):
            return pad_sequence([getattr(x, field) for x in examples], batch_first=True, padding_value=fill)
        # Qwen never sees labels. Shift once here, including the first prediction after CHUNK_END.
        logits = self.llm(inputs_embeds=pad("inputs_embeds"), attention_mask=pad("attention_mask"),
                          position_ids=pad("position_ids"), use_cache=False).logits
        y = pad("labels", IGNORE)[:, 1:].contiguous()
        loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                               y.reshape(-1), ignore_index=IGNORE, reduction="none").view_as(y)
        wait = y.eq(self.wait_id if self.wait_id is not None else -101)
        end = y.eq(self.eos_id)
        mask = torch.stack([(y != IGNORE) & ~wait & ~end, wait, end])
        sums = (loss.detach()[None] * mask).sum((1, 2))
        return loss.sum(), torch.cat([sums, mask.sum((1, 2)).float()])

    def groups(self):
        groups = {"projector": [], "lora": [], "control": []}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("projector."):
                kind = "projector"
            elif "lora_" in name:
                kind = "lora"
            elif name.startswith("control.") or name.endswith(".wait_row"):
                kind = "control"
            else:
                raise RuntimeError(f"unfrozen base parameter {name}")
            groups[kind].append(p)
        if (not groups["projector"] or not groups["lora"]
                or len(groups["control"]) != (4 if self.experiment == V4 else 0)):
            raise RuntimeError("missing optimizer group")
        return {k: v for k, v in groups.items() if v}

    def trainable(self):
        return {n: p for n, p in self.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def restore(self, weights):
        params = self.trainable()
        if params.keys() != weights.keys():
            raise ValueError("trainable parameter names differ")
        for name, param in params.items():
            if weights[name].shape != param.shape or weights[name].dtype != param.dtype:
                raise ValueError(f"checkpoint shape/dtype changed for {name}")
            param.copy_(weights[name])


def _load_public_projector(projector_file, multitask):
    if str(multitask) not in sys.path:
        sys.path.insert(0, str(multitask))
    from model.projector import EncoderProjectorLinearSiLU
    proj = EncoderProjectorLinearSiLU(SimpleNamespace(encoder_dim=25055, llm_dim=1536))
    ckpt = torch.load(str(projector_file), map_location="cpu", weights_only=True)
    state = {k.removeprefix("encoder_projector."): v for k, v in ckpt.items()
             if k.startswith("encoder_projector.")}
    if state.keys() != PROJECTOR_SHAPES.keys():
        raise ValueError(f"Unexpected projector keys in {projector_file}: {sorted(state.keys())}")
    for k, expected_shape in PROJECTOR_SHAPES.items():
        if tuple(state[k].shape) != expected_shape:
            raise ValueError(f"Projector shape mismatch for {k}: got {tuple(state[k].shape)}, expected {expected_shape}")
    proj.load_state_dict(state, strict=True)
    return proj.float()


def build_model(qwen_dir, projector_file, multitask, experiment, device, *, seed=None):
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if experiment not in (V4, FULL):
        raise ValueError(f"build_model expects V4-MFA or FULL, got {experiment}")
    verify_public_init_paths(qwen_dir, projector_file)
    tok = AutoTokenizer.from_pretrained(str(qwen_dir), local_files_only=True, use_fast=True)
    tok.add_special_tokens({"additional_special_tokens": ["<speech>"]}, replace_additional_special_tokens=False)
    llm = AutoModelForCausalLM.from_pretrained(str(qwen_dir), local_files_only=True,
                                              attn_implementation="eager", torch_dtype=torch.bfloat16)
    if llm.config.hidden_size != 1536 or tok.eos_token_id != llm.config.eos_token_id:
        raise ValueError("wrong tokenizer or language model")
    llm.requires_grad_(False)
    llm.config.use_cache = False
    if seed is not None:
        torch.manual_seed(seed)
    llm = get_peft_model(llm, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                                         task_type=TaskType.CAUSAL_LM, target_modules=TARGETS))
    proj = _load_public_projector(projector_file, multitask)
    return Interleaved(llm, proj, tok, experiment).to(device)


def build_offline_model(qwen_dir, projector_file, multitask, device):
    """Public half_audio_finetuned projector + frozen base Qwen2.5-1.5B-Instruct (no LoRA) for OFF."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    verify_public_init_paths(qwen_dir, projector_file)
    tok = AutoTokenizer.from_pretrained(str(qwen_dir), local_files_only=True, use_fast=True)
    tok.add_special_tokens({"additional_special_tokens": ["<speech>"]}, replace_additional_special_tokens=False)
    llm = AutoModelForCausalLM.from_pretrained(str(qwen_dir), local_files_only=True,
                                              attn_implementation="eager", torch_dtype=torch.bfloat16)
    if llm.config.hidden_size != 1536 or tok.eos_token_id != llm.config.eos_token_id:
        raise ValueError("wrong tokenizer or language model")
    llm.requires_grad_(False)
    proj = _load_public_projector(projector_file, multitask)
    proj.requires_grad_(False)
    return Interleaved(llm, proj, tok, OFF).to(device).eval()
