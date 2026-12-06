"""CPU unit tests for src/core.py (tiny random Qwen2 + the real tokenizer).  Run: python tests/test_core.py"""
import os, sys, traceback

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import torch
from transformers import AutoTokenizer, Qwen2Config, AutoModelForCausalLM
from peft import LoraConfig, TaskType, get_peft_model
import core

MODEL = "Qwen/Qwen2-1.5B-Instruct"
K = 3
tok = AutoTokenizer.from_pretrained(MODEL)
tok.add_special_tokens({"additional_special_tokens": [f"<|predictor_{i}|>" for i in range(1, K + 1)]})
PAD = tok.pad_token_id

ROWS = [{"messages": [
        {"role": "system", "content": "Convert natural language to SQL."},
        {"role": "user", "content": f"For db_id:[d{i}]\n\nHow many items are there in table {i}?"},
        {"role": "assistant", "content": f"SELECT count(*) FROM t{i};"}]} for i in range(6)]


def make_model():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      tie_word_embeddings=True)
    m = AutoModelForCausalLM.from_config(cfg)
    m = get_peft_model(m, LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, lora_dropout=0.0,
                                     target_modules=core.TARGET_MODULES))
    for n, p in m.named_parameters():
        if "lora_B" in n:
            p.data.normal_(0, 0.05)
    m.eval()
    return m


def batch_of(rows, k=K, views=True):
    exs = [core.build_example(tok, r["messages"], k, 512, views) for r in rows]
    return core.collate(exs, PAD)


def test_labels_mask_prompt_and_train_answer():
    for r in ROWS:
        ex = core.build_example(tok, r["messages"], K, 512, True)
        lab = [t for t in ex["labels"] if t != core.IGNORE]
        n_prompt = len(ex["labels"]) - len(lab)
        assert all(t == core.IGNORE for t in ex["labels"][:n_prompt])
        assert ex["labels"][n_prompt:] == ex["input_ids"][n_prompt:]
        text = tok.decode(lab)
        assert text.startswith(r["messages"][2]["content"]), text
        assert "<|im_end|>" in text, "the model must learn to stop"


def test_collate_keeps_labels_and_masks():
    b = batch_of(ROWS[:3])
    assert b["labels"].shape == b["input_ids"].shape
    short = int(b["attention_mask"].sum(dim=1).argmin())
    n = int(b["attention_mask"][short].sum())
    assert bool((b["labels"][short, n:] == core.IGNORE).all())
    assert bool((b["labels"][:, 0] == core.IGNORE).all())


def test_embedding_token_is_last_predictor_and_last_content_token():
    for r in ROWS[:3]:
        ex = core.build_example(tok, r["messages"], K, 512, True)
        assert tok.decode([ex["user_ids"][-3]]) == "<|predictor_1|>"
        assert tok.decode([ex["user_ids"][-2]]) == "<|im_end|>"
        assert tok.decode([ex["asst_ids"][-2]]) == "<|im_end|>"
        assert r["messages"][2]["content"].endswith(tok.decode([ex["asst_ids"][-3]]))


def test_as_user_views_are_well_formed_and_keep_the_readout_token():
    for r in ROWS[:3]:
        paper = core.build_example(tok, r["messages"], K, 512, True)
        ex = core.build_example(tok, r["messages"], K, 512, True, "as_user")
        assert ex["input_ids"] == paper["input_ids"] and ex["labels"] == paper["labels"], "main view must not change"
        a_text = tok.decode(ex["asst_ids"])
        assert "<|im_start|>assistant" not in a_text and r["messages"][0]["content"] in a_text, a_text
        assert r["messages"][0]["content"] in tok.decode(ex["user_ids"])
        assert tok.decode([ex["user_ids"][-3]]) == "<|predictor_1|>"
        assert r["messages"][2]["content"].endswith(tok.decode([ex["asst_ids"][-3]]))


def test_auto_readout_equals_minus_3_for_qwen():
    for vf in core.VIEW_FORMATS:
        for k in (0, 1, 3):
            for r in ROWS:
                ex = core.build_example(tok, r["messages"], k, 512, True, vf)
                assert ex["user_pos"] == len(ex["user_ids"]) - 3 and ex["asst_pos"] == len(ex["asst_ids"]) - 3, (vf, k)
    b = batch_of(ROWS[:4])
    h = torch.randn(b["user_ids"].shape + (8,))
    assert torch.equal(core.last_token_embedding(h, b["user_mask"], -3),
                       core.last_token_embedding(h, b["user_mask"], "auto", b["user_pos"]))


def test_auto_readout_on_another_chat_template():
    name = "allenai/OLMo-2-0425-1B-Instruct"
    try:
        other = AutoTokenizer.from_pretrained(name)
    except Exception:
        print("  (skipped: tokenizer of", name, "not in the HF cache; scripts/download_models.py downloads it)")
        return
    other.add_special_tokens({"additional_special_tokens": [f"<|predictor_{i}|>" for i in range(1, K + 1)]})
    for vf in core.VIEW_FORMATS:
        for r in ROWS[:3]:
            ex = core.build_example(other, r["messages"], K, 512, True, vf)
            assert other.decode([ex["user_ids"][ex["user_pos"]]]) == "<|predictor_1|>"
            assert r["messages"][2]["content"].endswith(other.decode([ex["asst_ids"][ex["asst_pos"]]]).strip())
            assert ex["user_pos"] != len(ex["user_ids"]) - 3, "this template should differ from Qwen's offset"


def test_template_date_is_fixed():
    text = core.chat_text(tok, ROWS[0]["messages"], add_generation_prompt=False)
    assert text == core.chat_text(tok, ROWS[0]["messages"], add_generation_prompt=False)


def test_lam_cov_and_token_norm_change_only_their_terms():
    m = make_model()
    m.train()
    b = batch_of(ROWS[:4])
    nt, ns = core.window_sizes([b])
    dev = torch.device("cpu")

    def loss(**kw):
        torch.manual_seed(0)
        state = core.JepaState(vic_bank=0, diag_bank=8)
        jepa = core.JepaConfig(views_dropout=False, **kw)
        with torch.no_grad():
            return float(core.micro_step(m, b, 1.0, -3, nt, ns, dev, jepa=jepa, state=state)[0])

    base = loss(lam_vic=0.0)
    var_only = loss(lam_vic=0.1, lam_cov=0.0)
    both = loss(lam_vic=0.1)  # lam_cov defaults to lam_vic: the published single VICReg weight
    assert var_only <= both and both > base
    tok_norm = loss(lam_vic=0.0, jepa_norm="token")
    assert tok_norm < base, "per-token normalisation divides the JEPA sum by more (tokens > samples)"


def test_predictor_init_uses_the_base_vocabulary():
    assert tok.vocab_size == tok.convert_tokens_to_ids("<|endoftext|>")  # same rows as the original code's init


def test_edits_change_meaning_and_reflections_are_involutions():
    import edits
    for ans in ["~((dog.*[0-9].*){3,})", "(([AEIOUaeiou])(.*))", "(.*)([A-Z])", ".*truck.*"]:
        got = {k: (e, d) for k, e, d in edits.regex_edits(ans)}
        assert got and all(e != ans for e, _ in got.values()), ans
        for k in ("negation", "direction"):  # reflections: applying the edit twice gives the answer back
            if k in got:
                back = {kk: ee for kk, ee, _ in edits.regex_edits(got[k][0])}
                assert back[k] == ans, (k, ans, got[k][0], back[k])
    k, e, d = [x for x in edits.regex_edits("(dog){3,}") if x[0] == "number"][0]
    assert e == "(dog){4,}" and d == 1.0
    assert edits.gsm8k_edits("so 18\n#### 18") == [("number", "so 18\n#### 19", 1.0)]


def test_equivariance_branch_trains_the_encoder_and_the_head():
    import edits
    m = make_model()
    m.train()
    params = [p for p in m.parameters() if p.requires_grad]
    exs = []
    for r in ROWS[:4]:
        ex = core.build_example(tok, r["messages"], K, 512, True)
        e = edits.choose(edits.regex_edits("(dog){3,}"), None, __import__("random").Random(0))
        exs.append(core.add_edit(tok, ex, r["messages"], K, "paper", e))
    b = core.collate(exs, PAD)
    head = core.EquiHead(32, 8, len(edits.KINDS))
    state = core.JepaState(core.EmaTarget(params, 0.99), None, vic_bank=0, diag_bank=8, equi=head)
    jepa = core.JepaConfig(views_dropout=False, lam_vic=0.1, lam_equi=1.0)
    nt, ns = core.window_sizes([b])
    loss, st = core.micro_step(m, b, 1.0, -3, nt, ns, torch.device("cpu"), jepa=jepa, state=state)
    loss.backward()
    assert {"equi_equi", "equi_topic_inv", "equi_assert_var", "equi_margin"} <= st.keys()
    assert head.assert_proj.weight.grad is not None and float(head.assert_proj.weight.grad.abs().sum()) > 0
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in params)
    a = torch.randn(5, 8)
    kind = torch.full((5,), edits.KIND_ID["negation"])
    twice = head.act(head.act(a, kind, torch.zeros(5), edits.KIND_ID["number"]), kind, torch.zeros(5), edits.KIND_ID["number"])
    assert torch.allclose(twice, a, atol=1e-5), "a reflection applied twice is the identity"


def test_lm_loss_matches_hf_loss():
    m = make_model()
    b = batch_of(ROWS[:4], views=False)
    with torch.no_grad():
        ref = m(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["labels"]).loss
        h = core.encode(m, b["input_ids"], b["attention_mask"])
        s, n = core.lm_loss_sum(m, h, b["labels"])
    assert abs(float(ref) - float(s) / n) < 1e-5, (float(ref), float(s) / n)


def test_embedding_independent_of_padding():
    m = make_model()
    b = batch_of(ROWS[:4])
    with torch.no_grad():
        hu = core.encode(m, b["user_ids"], b["user_mask"])
        e_batch = core.last_token_embedding(hu, b["user_mask"], -3)
        single = batch_of(ROWS[:1])
        hs = core.encode(m, single["user_ids"], single["user_mask"])
        e_single = core.last_token_embedding(hs, single["user_mask"], -3)
    assert torch.allclose(e_batch[0], e_single[0], atol=1e-5)


def test_lambda_zero_skips_jepa_and_has_same_lm_part():
    m = make_model()
    b = batch_of(ROWS[:4])
    dev = torch.device("cpu")
    nt, ns = core.window_sizes([b])
    only_lm = {k: v for k, v in b.items() if k in ("input_ids", "attention_mask", "labels")}
    _, s0 = core.micro_step(m, only_lm, 0.0, -3, nt, ns, dev)   # must not need the view tensors
    assert "jepa_sum" not in s0
    _, s1 = core.micro_step(m, b, 1.0, -3, nt, ns, dev)
    assert "jepa_sum" in s1
    assert abs(s0["lm_sum"] - s1["lm_sum"]) < 1e-4


def _grads(m, batches, lam):
    m.zero_grad()
    nt, ns = core.window_sizes(batches)
    for b in batches:
        loss, _ = core.micro_step(m, b, lam, -3, nt, ns, torch.device("cpu"))
        loss.backward()
    return {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}


def test_gradient_accumulation_is_exact():
    m = make_model()
    full = _grads(m, [batch_of(ROWS[:4])], lam=1.0)
    split = _grads(m, [batch_of(ROWS[:2]), batch_of(ROWS[2:4])], lam=1.0)
    assert full.keys() == split.keys() and len(full) > 0
    worst = max(float((full[k] - split[k]).abs().max()) for k in full)
    assert worst < 1e-5, worst


def test_vicreg_and_effective_rank_flag_collapse():
    torch.manual_seed(0)
    spread = torch.randn(64, 16) * 3.0
    const = torch.ones(64, 16) * 5.0 + 1e-3 * torch.randn(64, 16)
    v_ok, _ = core.vicreg(spread)
    v_bad, _ = core.vicreg(const)
    assert float(v_ok) < 1e-3 and float(v_bad) > 0.9, (float(v_ok), float(v_bad))
    assert core.effective_rank(spread) > 10 and core.effective_rank(torch.ones(64, 1) * torch.randn(1, 16)) < 1.5
    bank = torch.randn(32, 16) * 3.0
    z = (torch.ones(4, 16) * 5.0).requires_grad_()
    lv, lc = core.vicreg(z, bank)
    (lv + lc).backward()
    assert z.grad is not None and float(z.grad.abs().sum()) > 0


def test_ema_swap_restores_weights_and_uses_shadow():
    m = make_model()
    params = [p for p in m.parameters() if p.requires_grad]
    ema = core.EmaTarget(params, 0.5)
    before = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p in params:
            p.add_(1.0)
    ema.update()  # shadow = 0.5 * old + 0.5 * (old + 1) = old + 0.5
    with ema.swapped():
        assert all(torch.allclose(p, b + 0.5) for p, b in zip(params, before))
    assert all(torch.allclose(p, b + 1.0) for p, b in zip(params, before))


def test_stacked_views_equal_separate_passes():
    m = make_model()
    b = batch_of(ROWS[:4])
    with torch.no_grad():
        ids, mask = core._stack_views(b["user_ids"], b["user_mask"], b["asst_ids"], b["asst_mask"])
        both = core.view_embedding(core.encode(m, ids, mask), mask, -3, "last")
        u = core.view_embedding(core.encode(m, b["user_ids"], b["user_mask"]), b["user_mask"], -3, "last")
        a = core.view_embedding(core.encode(m, b["asst_ids"], b["asst_mask"]), b["asst_mask"], -3, "last")
    assert torch.allclose(both[:4], u, atol=1e-5) and torch.allclose(both[4:], a, atol=1e-5)


def test_repaired_branch_backprops_into_online_view_only():
    m = make_model()
    m.train()
    params = [p for p in m.parameters() if p.requires_grad]
    for layer, pool in ((-1, "last"), (1, "mean")):
        state = core.JepaState(core.EmaTarget(params, 0.99), core.Predictor(32, 16), vic_bank=8, diag_bank=8)
        jepa = core.JepaConfig(layer=layer, pool=pool, views_dropout=False, lam_vic=0.1)
        b = batch_of(ROWS[:4])
        nt, ns = core.window_sizes([b])
        before = [p.detach().clone() for p in params]
        m.zero_grad()
        loss, st = core.micro_step(m, b, 1.0, -3, nt, ns, torch.device("cpu"), jepa=jepa, state=state)
        loss.backward()
        assert all(torch.equal(p, q) for p, q in zip(params, before)), "EMA swap must leave the weights unchanged"
        assert "jepa_sum" in st and "vic_var" in st and len(state.diag_u) == 4
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in params)
        assert m.training, "dropout_off must restore train mode"
    d = core.embedding_diagnostics(state.diag_u.get(), state.diag_a.get())
    assert {"buf_margin", "eff_rank_u", "total_var_u", "uniformity"} <= d.keys()


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except Exception:
            failed += 1
            print("FAIL", name)
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
