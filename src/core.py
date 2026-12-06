"""core.py - building blocks shared by every training arm (data, views, losses, diagnostics).

Design rules:
  * labels are built here and are NEVER rebuilt by a collator (only the answer tokens are trained)
  * one code path for every arm: SFT is lam == 0 and the JEPA branch is not executed at all
  * the loss is normalised by the whole accumulation window (exact gradient accumulation)
  * logits (lm_head) are computed only at labelled positions (no full-vocab logits for all tokens)
  * the embedding is taken at a fixed offset from the end (default -3 = last [PRED] token for Qwen), or with
    last_token="auto" at the view's last content token found from the text (any chat template; -3 again for Qwen)
  * the repaired JEPA branch (JEPA-VE and its ablations) is separate code, so the published recipe stays unchanged
"""
from __future__ import annotations

import json
from contextlib import contextmanager, nullcontext

import torch
import torch.nn.functional as F

IGNORE = -100
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def lora_targets(model):
    """LoRA on every linear layer of the decoder (lm_head excluded). For a Llama-style Transformer (Qwen, Llama,
    OLMo, Granite, SmolLM) that is exactly TARGET_MODULES, which is returned unchanged so the adapters
    match the original LLM-JEPA code. Other architectures name their layers differently (Liquid LFM2: in_proj / w1-w3,
    Falcon-H1: + Mamba in_proj / out_proj, Falcon-Mamba: in_proj / x_proj / dt_proj / out_proj), so they get the
    same policy, all linear layers, by their own names."""
    names = {n.rsplit(".", 1)[-1] for n, m in model.named_modules()
             if isinstance(m, torch.nn.Linear) and not n.endswith("lm_head")}
    if getattr(model.config, "model_type", "") in MAMBA_TYPES:
        names -= PEFT_MAMBA_EXCLUDED  # peft 0.17 refuses LoRA on the Mamba mixer's out_proj (fused-kernel path)
    return TARGET_MODULES if names <= set(TARGET_MODULES) else sorted(names)


# peft >= 0.17 raises "Module 'out_proj' is incompatible with Mamba-based models" for these model types, so their
# LoRA covers every linear layer except the Mamba out_proj (attention o_proj in Falcon-H1 keeps its adapter)
MAMBA_TYPES = {"falcon_h1", "falcon_mamba", "mamba", "mamba2"}
PEFT_MAMBA_EXCLUDED = {"out_proj"}


# ----------------------------------------------------------------------------- data
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def add_predictors(text, k):
    """Append <|predictor_k|> ... <|predictor_1|> (same order as the original code)."""
    for j in range(k, 0, -1):
        text += f"<|predictor_{j}|>"
    return text


# Llama 3.x templates write today's date into the system header; a fixed date keeps every run's inputs identical.
# SmolLM3 and Granite 3.3 call strftime_now() instead: a template variable of that name shadows the global, so it
# returns the same fixed date. enable_thinking=False keeps hybrid reasoning models (Qwen3, SmolLM3, Granite 4.2) in
# answer mode: an empty <think></think> block in the prompt and no reasoning text in training targets or generations.
# Templates that do not use a variable ignore it (Qwen2: the rendered text is unchanged, test_core.py checks it).
TEMPLATE_KWARGS = {"date_string": "26 Jul 2024", "enable_thinking": False,
                   "strftime_now": lambda fmt: __import__("datetime").date(2024, 7, 26).strftime(fmt)}


def chat_text(tok, messages, add_generation_prompt):
    """apply_chat_template with fixed template variables. A template without a system role (Gemma) gets the
    system text folded into the first user turn."""
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                                       **TEMPLATE_KWARGS)
    except Exception:
        if messages[0]["role"] != "system" or len(messages) < 2:
            raise
        merged = [{"role": messages[1]["role"], "content": messages[0]["content"] + "\n\n" + messages[1]["content"]}]
        return tok.apply_chat_template(merged + messages[2:], tokenize=False,
                                       add_generation_prompt=add_generation_prompt, **TEMPLATE_KWARGS)


def _encode(tok, messages, add_generation_prompt):
    return tok(chat_text(tok, messages, add_generation_prompt), add_special_tokens=False)["input_ids"]


def _encode_view(tok, messages):
    """Token ids of a one-turn view and the index of its last content token (the last [PRED] token in the user
    view, the answer's last token in the answer view), found from the character offsets of the rendered text."""
    text = chat_text(tok, messages, add_generation_prompt=False)
    content = messages[-1]["content"]
    end = text.rfind(content) + len(content)
    assert end >= len(content), "view content not found in the rendered chat text"
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    pos = max(i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < end and b > a)
    return enc["input_ids"], pos


VIEW_FORMATS = ("paper", "as_user")


def view_messages(messages, k_pred, view_format):
    """The two single-turn views of a (system, user, assistant) example.

    paper   : [user + predictors] and [assistant], as the paper's code does for Qwen and Llama. The template then
              adds its default system prompt, and the answer view is an assistant turn with no user turn before it,
              a shape the model never sees elsewhere.
    as_user : both views are [dataset system, user turn]; the answer is the user turn's content (the paper's code
              does this for Gemma). Both views get the same, well-formed shape and the task's own instruction.
    """
    sys_msg, user, asst = messages
    q = add_predictors(user["content"], k_pred)
    if view_format == "paper":
        return [{"role": "user", "content": q}], [{"role": "assistant", "content": asst["content"]}]
    if view_format == "as_user":
        return [sys_msg, {"role": "user", "content": q}], [sys_msg, {"role": "user", "content": asst["content"]}]
    raise ValueError(f"unknown view_format {view_format!r}, expected one of {VIEW_FORMATS}")


def view_source(row):
    """The (system, user, assistant) messages the two JEPA views are built from. Usually the training messages;
    HellaSwag rows also carry "text" (the context) and "code" (the correct ending), and, as in the paper's code
    (reference/paper_finetune.py), the views are those two rather than the prompt with four options and the bare
    answer letter."""
    m = row["messages"]
    if row.get("text") and row.get("code"):
        return [m[0], {"role": "user", "content": row["text"][0]["content"]},
                {"role": "assistant", "content": row["code"][0]["content"]}]
    return m


def build_example(tok, messages, k_pred, max_length, with_views, view_format="paper", view_src=None):
    """view_src: the messages the views come from (view_source(row)); default: the training messages."""
    roles = [m["role"] for m in messages]
    assert roles == ["system", "user", "assistant"], f"unexpected roles {roles}"
    ids = _encode(tok, messages, add_generation_prompt=False)
    prompt_ids = _encode(tok, messages[:-1], add_generation_prompt=True)
    assert ids[: len(prompt_ids)] == prompt_ids, "prompt is not a prefix of the full chat"
    assert len(ids) <= max_length, f"sequence too long: {len(ids)} > {max_length}"
    labels = [IGNORE] * len(prompt_ids) + ids[len(prompt_ids):]
    ex = {"input_ids": ids, "labels": labels}
    if with_views:
        user, asst = view_messages(view_src or messages, k_pred, view_format)
        ex["user_ids"], ex["user_pos"] = _encode_view(tok, user)
        ex["asst_ids"], ex["asst_pos"] = _encode_view(tok, asst)
    return ex


def add_edit(tok, ex, messages, k_pred, view_format, edit):
    """Attach one counterfactual edit of the answer (edits.py) as a third view: edit_ids / edit_pos, its kind id
    and delta. No applicable edit: the answer view is copied and kind = -1, so the row is skipped by the loss."""
    import edits as edits_mod
    if edit is None:
        ex["edit_ids"], ex["edit_pos"], ex["edit_kind"], ex["edit_delta"] = ex["asst_ids"], ex["asst_pos"], -1, 0.0
        return ex
    kind, text, delta = edit
    edited = [messages[0], messages[1], {"role": "assistant", "content": text}]
    _, asst = view_messages(edited, k_pred, view_format)
    ex["edit_ids"], ex["edit_pos"] = _encode_view(tok, asst)
    ex["edit_kind"], ex["edit_delta"] = edits_mod.KIND_ID[kind], float(delta)
    return ex


def _pad(seqs, pad_value):
    longest = max(len(s) for s in seqs)
    out = torch.full((len(seqs), longest), pad_value, dtype=torch.long)
    mask = torch.zeros((len(seqs), longest), dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = 1
    return out, mask


def collate(batch, pad_id):
    """Right-padding collator. Labels are padded with IGNORE and are never overwritten."""
    b = {}
    b["input_ids"], b["attention_mask"] = _pad([x["input_ids"] for x in batch], pad_id)
    b["labels"], _ = _pad([x["labels"] for x in batch], IGNORE)
    if "user_ids" in batch[0]:
        b["user_ids"], b["user_mask"] = _pad([x["user_ids"] for x in batch], pad_id)
        b["asst_ids"], b["asst_mask"] = _pad([x["asst_ids"] for x in batch], pad_id)
        b["user_pos"] = torch.tensor([x["user_pos"] for x in batch], dtype=torch.long)
        b["asst_pos"] = torch.tensor([x["asst_pos"] for x in batch], dtype=torch.long)
    if "edit_ids" in batch[0]:
        b["edit_ids"], b["edit_mask"] = _pad([x["edit_ids"] for x in batch], pad_id)
        b["edit_pos"] = torch.tensor([x["edit_pos"] for x in batch], dtype=torch.long)
        b["edit_kind"] = torch.tensor([x["edit_kind"] for x in batch], dtype=torch.long)
        b["edit_delta"] = torch.tensor([x["edit_delta"] for x in batch], dtype=torch.float)
    return b


# ----------------------------------------------------------------------------- model
def init_predictor_embeddings(model, tok, k):
    """Give the <|predictor_i|> rows a deterministic init (mean of the real vocabulary rows)."""
    names = [f"<|predictor_{i}|>" for i in range(1, k + 1)]
    ids = tok.convert_tokens_to_ids(names)
    if max(ids) >= model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tok))
    emb = model.get_input_embeddings()
    n_real = min(tok.vocab_size, emb.weight.shape[0])  # base vocabulary without added tokens (Qwen: <|endoftext|>)
    with torch.no_grad():
        mean = emb.weight[:n_real].float().mean(dim=0)
        for i in ids:
            emb.weight[i] = mean.to(emb.weight.dtype)


def load_model_and_tokenizer(model_name, k_pred, lora_rank, dtype, device, grad_ckpt, seed):
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if k_pred > 0:
        tok.add_special_tokens({"additional_special_tokens": [f"<|predictor_{i}|>" for i in range(1, k_pred + 1)]})
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    model.config.use_cache = False
    if k_pred > 0:
        init_predictor_embeddings(model, tok, k_pred)
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    torch.manual_seed(seed)  # LoRA init depends on this seed
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, inference_mode=False, r=lora_rank,
                     lora_alpha=2 * lora_rank, lora_dropout=0.1, target_modules=lora_targets(model))
    model = get_peft_model(model, cfg)
    model.to(device)
    return model, tok


def inner_lm(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def decoder(model):
    """The decoder stack without the LM head: `.model` for Transformers and hybrids, `.backbone` for Mamba."""
    lm = inner_lm(model)
    return getattr(lm, lm.base_model_prefix)


def lm_logits(model, h):
    """lm_head plus the logit post-processing the architecture's own forward() applies, so the loss equals the
    HF loss for every family (test_archs.py checks it): Granite divides by logits_scaling, Falcon-H1 multiplies
    by lm_head_multiplier, Gemma soft-caps. For Qwen, Llama, OLMo, SmolLM, LFM2 and Mamba this is lm_head alone."""
    lm = inner_lm(model)
    cfg = lm.config.get_text_config()
    logits = lm.lm_head(h)
    if getattr(cfg, "logits_scaling", None) not in (None, 1, 1.0):
        logits = logits / cfg.logits_scaling
    if getattr(cfg, "lm_head_multiplier", None) not in (None, 1, 1.0):
        logits = logits * cfg.lm_head_multiplier
    if getattr(cfg, "final_logit_softcapping", None):
        logits = torch.tanh(logits / cfg.final_logit_softcapping) * cfg.final_logit_softcapping
    return logits


def encode(model, ids, mask, layer=-1):
    """Hidden states without computing any logits. layer=-1: final layer (after the final norm);
    layer=L >= 0: output of decoder layer L (0 = the token embeddings), as in hidden_states[L]."""
    if layer == -1:
        return decoder(model)(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    out = decoder(model)(input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=True)
    return out.hidden_states[layer]


# ----------------------------------------------------------------------------- losses
def lm_loss_sum(model, hidden, labels):
    """Summed next-token cross-entropy, lm_head applied only at labelled positions."""
    h = hidden[:, :-1, :]
    tgt = labels[:, 1:]
    sel = tgt != IGNORE
    n = int(sel.sum().item())
    assert n > 0, "batch has no labelled tokens"
    logits = lm_logits(model, h[sel]).float()
    return F.cross_entropy(logits, tgt[sel], reduction="sum"), n


def last_token_embedding(hidden, mask, offset, pos=None):
    """Hidden state at (length + offset) of every right-padded row; offset=-1 is the last real token.
    offset="auto": at `pos`, each row's last content token (from collate's user_pos / asst_pos)."""
    if offset == "auto":
        assert pos is not None, 'last_token="auto" needs the view positions from collate'
        return hidden[torch.arange(hidden.size(0), device=hidden.device), pos.to(hidden.device)]
    idx = mask.sum(dim=1) + offset
    assert bool((idx >= 0).all()), "offset points before the start of a sequence"
    return hidden[torch.arange(hidden.size(0), device=hidden.device), idx]


def view_embedding(hidden, mask, offset, pool, pos=None):
    """One vector per row: 'last' = the read-out token (see last_token_embedding); 'mean' = mean over all real tokens."""
    if pool == "last":
        return last_token_embedding(hidden, mask, offset, pos)
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(dim=1) / m.sum(dim=1)


def jepa_cosine_sum(u, a):
    cos = F.cosine_similarity(u.float(), a.float(), dim=-1)
    return (1.0 - cos).sum()


def infonce_sum(u, a, negatives, temp):
    """Summed InfoNCE: each u must pick its own a among the batch targets plus a queue of earlier targets."""
    un = F.normalize(u.float(), dim=-1)
    cand = torch.cat([a.float(), negatives.float()]) if negatives is not None else a.float()
    logits = un @ F.normalize(cand, dim=-1).T / temp
    return F.cross_entropy(logits, torch.arange(u.size(0), device=u.device), reduction="sum")


def vicreg(z, bank=None, gamma=1.0, eps=1e-4):
    """VICReg variance + covariance penalties (Bardes et al., 2022) on embeddings z (n, d), fp32.

    The constant encoder scores the worst possible variance term, so collapse is no longer a minimum.
    Two changes for LLM hidden states: rows of `bank` (detached embeddings of earlier steps) are
    added to the statistics, because a micro-batch of 4-16 rows cannot estimate 1,536 variances; and the
    covariance term uses correlations, because a few outlier dimensions of the residual stream have variances
    in the thousands and would otherwise dominate the loss. Gradients flow only through z.
    """
    z = z.float()
    full = torch.cat([z, bank.float()]) if bank is not None and len(bank) else z
    n, d = full.shape
    assert n > 2, "vicreg needs at least 3 rows; raise micro_bs or --vic_bank"
    zc = full - full.mean(dim=0, keepdim=True)
    var = zc.pow(2).sum(dim=0) / (n - 1)
    std = torch.sqrt(var + eps)
    l_var = F.relu(gamma - std).pow(2).mean()
    zs = zc / std
    corr = (zs.T @ zs) / (n - 1)
    l_cov = (corr.pow(2).sum() - corr.diagonal().pow(2).sum()) / d
    return l_var, l_cov


@torch.no_grad()
def effective_rank(z, eps=1e-12):
    """exp(entropy) of the normalised singular values of the centred rows (Roy & Vetterli, 2007): ~1 for a
    collapsed set, up to min(n - 1, d) when every direction is used equally."""
    zc = z.float() - z.float().mean(dim=0)
    s = torch.linalg.svdvals(zc)
    p = s / (s.sum() + eps)
    p = p[p > eps]
    return float(torch.exp(-(p * p.log()).sum()))


@torch.no_grad()
def embedding_diagnostics(u, a):
    """Collapse diagnostics over a buffer of (u, a) pairs : margin, retrieval among
    all buffer rows, effective rank, total variance, alignment and uniformity (Wang & Isola, 2020)."""
    u, a = u.float(), a.float()
    n = u.size(0)
    un, an = F.normalize(u, dim=-1), F.normalize(a, dim=-1)
    sim = un @ an.T
    pos = sim.diag()
    out = {"buf_n": n, "buf_cos_pos": pos.mean().item(),
           "buf_cos_neg": ((sim.sum() - pos.sum()) / (n * (n - 1))).item()}
    out["buf_margin"] = out["buf_cos_pos"] - out["buf_cos_neg"]
    out["buf_retrieval"] = ((sim > pos.unsqueeze(1)).sum(dim=1) == 0).float().mean().item()
    out["eff_rank_u"] = effective_rank(u)
    out["eff_rank_a"] = effective_rank(a)
    out["total_var_u"] = (u - u.mean(0)).pow(2).sum(1).mean().item()
    out["total_var_a"] = (a - a.mean(0)).pow(2).sum(1).mean().item()
    out["alignment"] = (un - an).pow(2).sum(1).mean().item()
    out["uniformity"] = torch.log(torch.exp(-2 * torch.cdist(un, un).pow(2)).mean()).item()
    return out


class RowBank:
    """Fixed-size FIFO of detached rows (VICReg statistics, InfoNCE negatives, diagnostics)."""

    def __init__(self, size):
        self.size, self.rows = size, None

    def push(self, x):
        x = x.detach().float()
        self.rows = x if self.rows is None else torch.cat([self.rows, x])[-self.size:]

    def get(self):
        return self.rows

    def __len__(self):
        return 0 if self.rows is None else len(self.rows)


class Predictor(torch.nn.Module):
    """Residual MLP g(u) = u + W2 gelu(W1 LN(u)). W2 starts at zero, so g starts as the identity."""

    def __init__(self, d, hidden):
        super().__init__()
        self.norm = torch.nn.LayerNorm(d)
        self.fc1 = torch.nn.Linear(d, hidden)
        self.fc2 = torch.nn.Linear(hidden, d)
        torch.nn.init.zeros_(self.fc2.weight)
        torch.nn.init.zeros_(self.fc2.bias)

    def forward(self, u):
        u = u.float()
        return u + self.fc2(F.gelu(self.fc1(self.norm(u))))


class EquiHead(torch.nn.Module):
    """Equivariance to counterfactual answer edits. The embedding is split
    into an assertion part a (what the answer claims) and a topic part t (what it is about), each a linear map of
    the layer-normed embedding into k dimensions. An edit acts on a only: direction, negation and substitution are
    reflections A(a) = a - 2 (a.v)v in a learned mirror per kind (A(A(a)) = a); a number edit is a shift along a
    learned axis by its delta. Four losses (all fp32):
      equi       ||a' - A(a)||^2 / k   the edit moves the assertion by its action
      topic_inv  ||t' - t||^2 / k      the topic does not move
      assert_var VICReg on [a; a']     the assertion space cannot collapse (collapsing would make equi trivial)
      mirror_sep relu(1 - std(a.v))    points stay off each mirror plane (on the plane a reflection does nothing)"""

    def __init__(self, d, k, n_kinds):
        super().__init__()
        self.assert_proj = torch.nn.Linear(d, k)
        self.topic_proj = torch.nn.Linear(d, k)
        self.mirror = torch.nn.Parameter(torch.randn(n_kinds, k) / k ** 0.5)
        self.shift = torch.nn.Parameter(torch.randn(k) / k ** 0.5)

    def project(self, h):
        z = F.layer_norm(h.float(), h.shape[-1:])
        return self.assert_proj(z), self.topic_proj(z)

    def act(self, a, kind, delta, number_id):
        v = F.normalize(self.mirror[kind], dim=-1)
        refl = a - 2 * (a * v).sum(-1, keepdim=True) * v
        num = a + delta[:, None] * self.shift[None]
        return torch.where((kind == number_id)[:, None], num, refl)

    def loss(self, h, h_edit, kind, delta, number_id):
        a, t = self.project(h)
        a2, t2 = self.project(h_edit)
        k = a.shape[-1]
        lv, lc = vicreg(torch.cat([a, a2]))
        parts = {"equi": ((a2 - self.act(a, kind, delta, number_id)) ** 2).sum(-1).mean() / k,
                 "topic_inv": ((t2 - t) ** 2).sum(-1).mean() / k,
                 "assert_var": lv + lc}
        sep = []
        for kid in kind.unique().tolist():
            if kid != number_id:
                s_ = (a[kind == kid] * F.normalize(self.mirror[kid], dim=-1)).sum(-1)
                if len(s_) > 2:
                    sep.append(F.relu(1.0 - s_.std()))
        parts["mirror_sep"] = torch.stack(sep).mean() if sep else a.new_zeros(())
        return parts

    @torch.no_grad()
    def margin(self, h, h_edit):
        """Distance between an answer and its edit in the assertion space, relative to the spread of that space."""
        a, _ = self.project(h)
        a2, _ = self.project(h_edit)
        spread = float(torch.cat([a, a2]).std(0).norm())
        return (a2 - a).norm(dim=-1) / (spread + 1e-6)


class EmaTarget:
    """EMA copy of the trainable (LoRA) weights; the frozen base model is shared, so no second model is needed.
    Use: with ema.swapped(): encode the target view under no_grad. Do this BEFORE any online forward pass of the
    micro-step, because the swap writes into the parameters in place."""

    def __init__(self, params, m):
        self.params, self.m = list(params), m
        self.shadow = [p.detach().clone().float() for p in self.params]

    @torch.no_grad()
    def update(self):
        for s, p in zip(self.shadow, self.params):
            s.mul_(self.m).add_(p.detach().float(), alpha=1.0 - self.m)

    @contextmanager
    def swapped(self):
        saved = [p.detach().clone() for p in self.params]
        with torch.no_grad():
            for s, p in zip(self.shadow, self.params):
                p.copy_(s.to(p.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for v, p in zip(saved, self.params):
                    p.copy_(v)


@contextmanager
def dropout_off(model):
    """Views are encoded without dropout: two passes would otherwise get independent masks,
    and a constant output is the only one that is invariant to them. eval() also turns gradient checkpointing
    off for these passes (more memory, less time); gradients still flow."""
    was = model.training
    model.eval()
    try:
        yield
    finally:
        if was:
            model.train()


@torch.no_grad()
def alignment_diagnostics(u, a):
    un = F.normalize(u.float(), dim=-1)
    an = F.normalize(a.float(), dim=-1)
    sim = un @ an.T
    bsz = sim.size(0)
    out = {"cos_pos": sim.diag().mean().item(), "cos_neg": float("nan"), "retrieval_acc": float("nan")}
    if bsz > 1:
        out["cos_neg"] = ((sim.sum() - sim.diag().sum()) / (bsz * (bsz - 1))).item()
        out["retrieval_acc"] = (sim.argmax(dim=1) == torch.arange(bsz, device=sim.device)).float().mean().item()
    return out


def window_sizes(batches):
    """(number of labelled tokens, number of samples) over a whole accumulation window."""
    tokens = sum(int((b["labels"][:, 1:] != IGNORE).sum().item()) for b in batches)
    samples = sum(b["labels"].size(0) for b in batches)
    return tokens, samples


class JepaConfig:
    """Settings of the repaired JEPA branch. Defaults reproduce nothing on their own:
    train.py fills every field from the command line."""

    def __init__(self, layer=-1, pool="last", views_dropout=True, loss="cosine", temp=0.07, lam_vic=0.0,
                 vic_gamma=1.0, lam_cov=None, jepa_norm="sample", lam_equi=0.0):
        self.layer, self.pool, self.views_dropout = layer, pool, views_dropout
        self.loss, self.temp, self.lam_vic, self.vic_gamma = loss, temp, lam_vic, vic_gamma
        # lam_cov: weight of the covariance term (None = lam_vic, VICReg's single weight). The correlation
        # penalty is large at initialisation (about 60-110), so it is weighted separately.
        self.lam_cov = lam_vic if lam_cov is None else lam_cov
        # jepa_norm "sample": the JEPA sum is divided by the samples of the window (as published); "token": by the
        # labelled tokens, like the LM loss, so lambda weighs JEPA against one answer token on every dataset
        assert jepa_norm in ("sample", "token"), jepa_norm
        self.jepa_norm = jepa_norm
        self.lam_equi = lam_equi  # weight of the four equivariance losses ; needs state.equi and edit views


class JepaState:
    """Objects that live across steps: EMA target, predictor head and the row banks."""

    def __init__(self, ema=None, predictor=None, vic_bank=0, nce_bank=0, diag_bank=256, equi=None):
        self.ema, self.predictor, self.equi = ema, predictor, equi
        self.vic_u, self.vic_a = RowBank(vic_bank), RowBank(vic_bank)
        self.nce = RowBank(nce_bank) if nce_bank else None
        self.diag_u, self.diag_a = RowBank(diag_bank), RowBank(diag_bank)


def _stack_views(ids1, m1, ids2, m2):
    """Right-pad two view batches to one width and stack them, so both views cost one forward pass. This is the
    paper's single-pass packing (--additive_mask, block-diagonal attention) without its side effect: here each
    view keeps positions 0..n-1, while the packed answer view starts at the length of the user view."""
    w = max(ids1.size(1), ids2.size(1))
    pad = lambda x: F.pad(x, (0, w - x.size(1)), value=0)
    return torch.cat([pad(ids1), pad(ids2)]), torch.cat([pad(m1), pad(m2)])


def _repaired_jepa(model, batch, lam, last_token, window_tokens, window_samples, jepa, state, total, stats, target):
    """Repaired JEPA branch. a is the target: `target` (EMA weights, no gradient, computed by
    micro_step before any online pass) when state.ema is set, otherwise the online model (gradient into both
    views, as in the paper). The JEPA loss compares g(u) with a."""
    n = batch["user_ids"].size(0)
    emb = lambda h, m, pos: view_embedding(h, m, last_token, jepa.pool, pos).float()
    views = (lambda: nullcontext()) if jepa.views_dropout else (lambda: dropout_off(model))  # a fresh context per pass
    if target is not None:
        a = target
        with views():
            u = emb(encode(model, batch["user_ids"], batch["user_mask"], jepa.layer), batch["user_mask"],
                    batch.get("user_pos"))
    else:
        ids, mask = _stack_views(batch["user_ids"], batch["user_mask"], batch["asst_ids"], batch["asst_mask"])
        pos = torch.cat([batch["user_pos"], batch["asst_pos"]]) if "user_pos" in batch else None
        with views():
            both = emb(encode(model, ids, mask, jepa.layer), mask, pos)
        u, a = both[:n], both[n:]
    p = state.predictor(u) if state.predictor is not None else u
    if jepa.loss == "infonce":
        jsum = infonce_sum(p, a, state.nce.get() if state.nce is not None else None, jepa.temp)
    else:
        jsum = jepa_cosine_sum(p, a)
    total = total + lam * jsum / (window_tokens if jepa.jepa_norm == "token" else window_samples)
    stats["jepa_sum"] = jsum.item()
    if jepa.lam_vic > 0 or jepa.lam_cov > 0:
        # a batch statistic: weighted by this micro-batch's share of the window, so accumulation stays an average
        lv, lc = vicreg(u, state.vic_u.get(), jepa.vic_gamma)
        if target is None:
            av, ac = vicreg(a, state.vic_a.get(), jepa.vic_gamma)
            lv, lc = lv + av, lc + ac
        total = total + (jepa.lam_vic * lv + jepa.lam_cov * lc) * n / window_samples
        stats["vic_var"], stats["vic_cov"] = lv.item(), lc.item()
    if jepa.lam_equi > 0 and state.equi is not None and "edit_kind" in batch:
        sel = batch["edit_kind"] >= 0
        if int(sel.sum()) > 0:
            import edits as edits_mod
            # online encoder on the answer and its edit (one stacked pass): the edit must move the embedding
            ids, mask = _stack_views(batch["asst_ids"][sel], batch["asst_mask"][sel], batch["edit_ids"][sel],
                                     batch["edit_mask"][sel])
            pos = torch.cat([batch["asst_pos"][sel], batch["edit_pos"][sel]])
            with views():
                both = emb(encode(model, ids, mask, jepa.layer), mask, pos)
            m = int(sel.sum())
            parts = state.equi.loss(both[:m], both[m:], batch["edit_kind"][sel], batch["edit_delta"][sel],
                                    edits_mod.KIND_ID["number"])
            total = total + jepa.lam_equi * sum(parts.values()) * m / window_samples
            for key, val in parts.items():
                stats["equi_" + key] = float(val)
            stats["equi_margin"] = float(state.equi.margin(both[:m], both[m:]).mean())
    stats.update(alignment_diagnostics(p, a))
    state.vic_u.push(u)
    state.vic_a.push(a)
    if state.nce is not None:
        state.nce.push(a)
    state.diag_u.push(p)
    state.diag_a.push(a)
    return total


def micro_step(model, batch, lam, last_token, window_tokens, window_samples, device, autocast_dtype=None,
               jepa=None, state=None):
    """Forward one micro-batch. Returns (loss_to_backward, stats).

    loss = lm_sum / window_tokens + lam * jepa_sum / window_samples, so summing the losses of all
    micro-batches in a window equals the loss of one big batch (exact gradient accumulation).
    lam == 0 means plain SFT: the JEPA branch (extra forward passes) is not executed at all.
    jepa=None runs the original static cosine recipe unchanged; a JepaConfig (with a JepaState) runs the repaired
    branch. The EMA target pass runs first because it swaps the LoRA weights in place.
    """
    batch = {k: v.to(device) for k, v in batch.items()}
    ctx = torch.autocast(device_type=device.type, dtype=autocast_dtype) if autocast_dtype is not None else nullcontext()
    target = None
    if jepa is not None and lam > 0 and state.ema is not None:
        # The EMA pass gets its OWN autocast region. Inside one shared region, autocast would cache the bf16 cast
        # of each fp32 LoRA weight at its first use, which is this no-grad pass with the EMA weights swapped in; the
        # online pass below would then reuse the cached EMA casts, no gradient would reach the LoRA weights, and the
        # online model would never train. torch.clear_autocast_cache() below makes the separation explicit.
        ctx_t = torch.autocast(device_type=device.type, dtype=autocast_dtype) if autocast_dtype is not None else nullcontext()
        with ctx_t, state.ema.swapped(), torch.no_grad(), dropout_off(model):
            ha = encode(model, batch["asst_ids"], batch["asst_mask"], jepa.layer)
            target = view_embedding(ha, batch["asst_mask"], last_token, jepa.pool, batch.get("asst_pos")).float()
        if autocast_dtype is not None:
            torch.clear_autocast_cache()
    with ctx:
        hidden = encode(model, batch["input_ids"], batch["attention_mask"])
        lm_sum, n_tok = lm_loss_sum(model, hidden, batch["labels"])
        total = lm_sum / window_tokens
        stats = {"lm_sum": lm_sum.item(), "n_tok": n_tok, "n_samples": int(batch["labels"].size(0))}
        if lam > 0 and jepa is not None:
            total = _repaired_jepa(model, batch, lam, last_token, window_tokens, window_samples, jepa, state, total,
                                   stats, target)
        elif lam > 0:
            hu = encode(model, batch["user_ids"], batch["user_mask"])
            ha = encode(model, batch["asst_ids"], batch["asst_mask"])
            u = last_token_embedding(hu, batch["user_mask"], last_token, batch.get("user_pos"))
            a = last_token_embedding(ha, batch["asst_mask"], last_token, batch.get("asst_pos"))
            jsum = jepa_cosine_sum(u, a)
            total = total + lam * jsum / window_samples
            stats["jepa_sum"] = jsum.item()
            stats.update(alignment_diagnostics(u, a))
            if state is not None:  # diagnostics only, the loss is unchanged
                state.diag_u.push(u)
                state.diag_a.push(a)
    return total, stats


# ----------------------------------------------------------------------------- Falcon-H1 decode shape (transformers 4.57.x)
def _patch_falcon_h1_gated_norm():
    """FalconH1RMSNormGated squeezes [batch, 1, dim] to [batch, dim] on a one-token decode step. In the naive
    (no mamba-ssm kernels) path the mixer output then lacks its sequence axis and the residual add broadcasts
    [b, 1, h] + [b, h] -> [b, b, h], so cached generation crashes in attention for batch > 1 (models with
    mamba_rms_norm=True: Falcon-H1-3B and -7B). Keep the sequence axis when the input had one."""
    try:
        from transformers.models.falcon_h1 import modeling_falcon_h1 as m
    except Exception:
        return
    cls = m.FalconH1RMSNormGated
    if getattr(cls, "_ljepa_patched", False):
        return
    orig = cls.forward

    def forward(self, hidden_states, gate=None):
        out = orig(self, hidden_states, gate)
        if hidden_states.dim() == 3 and out.dim() == 2:
            out = out.unsqueeze(1)
        return out

    cls.forward = forward
    cls._ljepa_patched = True


_patch_falcon_h1_gated_norm()
