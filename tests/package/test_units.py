"""Unit tests: config, data formats, views, losses, diagnostics, scorers."""
import json

import numpy as np
import pytest
import torch

import llm_jepa as lj
from llm_jepa import data as D
from llm_jepa.cli import build_parser


# ---------------------------------------------------------------------------------------------------- config
@pytest.mark.parametrize("name", lj.preset_names())
def test_presets_are_valid(name):
    cfg = lj.TrainConfig.from_preset(name, train_file="x.jsonl")
    cfg.validate()
    assert cfg.objective in ("sft", "static", "jepa")


def test_config_roundtrip_and_errors(tmp_path):
    cfg = lj.TrainConfig.from_preset("jepa-ve", lr=3e-5, lora_target_modules=["q_proj"])
    p = str(tmp_path / "c.json")
    cfg.save(p)
    assert lj.TrainConfig.load(p) == cfg
    yml = tmp_path / "c.yaml"
    yml.write_text("preset: llm-jepa\nlr: 0.0002\nlast_token: -3\n")
    c2 = lj.TrainConfig.load(str(yml))
    assert c2.objective == "static" and c2.lr == 2e-4 and c2.last_token == -3
    with pytest.raises(ValueError):
        lj.TrainConfig.from_dict({"not_a_field": 1})
    with pytest.raises(ValueError):
        lj.TrainConfig(objective="static", ema_momentum=0.9).validate()
    with pytest.raises(ValueError):
        lj.TrainConfig(objective="jepa", lam=0).validate()


def test_cli_flags_cover_every_field(tmp_path, capsys):
    from llm_jepa.cli import main
    main(["train", "--preset", "jepa-ve", "--train-file", "t.jsonl", "--lr", "2e-5", "--no-use-lora",
          "--lora-target-modules", "q_proj,v_proj", "--last-token", "-3", "--dry-run"])
    out = json.loads(capsys.readouterr().out)
    assert out["lr"] == 2e-5 and out["use_lora"] is False and out["lora_target_modules"] == ["q_proj", "v_proj"]
    assert out["last_token"] == -3 and out["ema_momentum"] == 0.996
    build_parser().parse_args(["eval", "--run", "x", "--data", "y.jsonl"])


# ---------------------------------------------------------------------------------------------------- data
def test_row_formats():
    sp = "Be brief."
    assert D.normalise_row({"prompt": "q", "completion": "a"})["messages"][-1] == {"role": "assistant", "content": "a"}
    r = D.normalise_row({"question": "q", "answer": ["x", "y"]}, system_prompt=sp)
    assert r["messages"][0] == {"role": "system", "content": sp} and r["messages"][-1]["content"] == "x; y"
    r = D.normalise_row({"instruction": "do", "input": "this", "output": "done"})
    assert r["messages"][0]["content"] == "do\n\nthis"
    r = D.normalise_row({"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "yo"}]})
    assert [m["role"] for m in r["messages"]] == ["user", "assistant"]
    r = D.normalise_row({"q": "a?", "z": "b"}, question_field="q", answer_field="z")
    assert r["messages"][-2]["content"] == "a?"
    r = D.normalise_row({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
                         "view_question": "ctx", "view_answer": "end"})
    u, a = D.view_messages(r, 2, "paper")
    assert u[-1]["content"] == "ctx<|predictor_2|><|predictor_1|>" and a[-1]["content"] == "end"
    with pytest.raises(ValueError):
        D.normalise_row({"foo": 1})
    with pytest.raises(ValueError):
        D.normalise_row({"messages": [{"role": "assistant", "content": "a"}, {"role": "user", "content": "q"}]})


def test_load_rows_csv(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("question,answer\nwhat,that\nwho,me\n")
    rows = lj.load_rows(str(p))
    assert len(rows) == 2 and rows[1]["messages"][-1]["content"] == "me"


def test_build_example_labels_and_readout(tiny_model_dir, rows):
    from llm_jepa.modeling import load_tokenizer
    tok = load_tokenizer(tiny_model_dir, k_pred=1)
    r = D.normalise_row(rows[0])
    for fmt in ("paper", "as_user"):
        ex = D.build_example(tok, r, 1, 512, True, fmt)
        trained = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != D.IGNORE]
        assert tok.decode(trained).startswith(r["messages"][-1]["content"])
        assert tok.convert_ids_to_tokens(ex["user_ids"][ex["user_pos"]]) == "<|predictor_1|>"
        assert ex["user_pos"] == len(ex["user_ids"]) - 3  # ChatML: content, <|im_end|>, "\n"
        assert tok.decode(ex["asst_ids"][: ex["asst_pos"] + 1]).endswith(r["messages"][-1]["content"])
    assert D.build_example(tok, r, 1, 5, True) is None
    b = D.collate([D.build_example(tok, D.normalise_row(x), 1, 512, True) for x in rows[:3]], tok.pad_token_id)
    assert b["input_ids"].shape == b["labels"].shape and (b["labels"][b["attention_mask"] == 0] == D.IGNORE).all()


# ---------------------------------------------------------------------------------------------------- losses
def test_losses():
    torch.manual_seed(0)
    z = torch.randn(64, 16)
    assert float(lj.cosine_sum(z, z)) == pytest.approx(0.0, abs=1e-5)
    v_rand, _ = lj.vicreg(z)
    v_const, _ = lj.vicreg(torch.ones(64, 16) + 1e-3 * torch.randn(64, 16))
    assert v_const > 0.9 > v_rand  # a constant encoder gets the worst variance term
    assert float(lj.infonce_sum(z, z, temp=0.05)) < float(lj.infonce_sum(z, z.flip(0), temp=0.05))
    p = lj.Predictor(16, 8)
    assert torch.allclose(p(z), z, atol=1e-6)  # starts as the identity
    bank = lj.RowBank(10)
    for _ in range(3):
        bank.push(torch.randn(4, 16))
    assert len(bank) == 10


def test_ema_swap_restores_weights():
    w = torch.nn.Parameter(torch.ones(3))
    ema = lj.EmaTarget([w], 0.5)
    with torch.no_grad():
        w.add_(1.0)
    ema.update()
    with ema.swapped():
        assert torch.allclose(w, torch.full((3,), 1.5))
    assert torch.allclose(w, torch.full((3,), 2.0))


# ---------------------------------------------------------------------------------------------------- diagnostics
def test_collapse_report():
    rng = np.random.default_rng(0)
    u = rng.normal(size=(200, 64))
    healthy = lj.collapse_report(u, u + 0.1 * rng.normal(size=u.shape))
    assert healthy["margin"] > 0.5 and healthy["retrieval100"] > 0.9 and healthy["gates"]["margin"] == "healthy"
    shared = 50 * np.ones(64)
    collapsed = lj.collapse_report(shared + u, shared + u + 0.1 * rng.normal(size=u.shape))
    assert collapsed["cos_pos"] > 0.99 and collapsed["gates"]["margin"] == "collapsed"
    assert collapsed["retrieval100_c"] > 0.9  # the centred embeddings still pair questions with answers


def test_scorers():
    assert lj.final_number("so 3+4 = 7 #### 1,234.50") == "1234.5"
    assert lj.METRICS["gsm8k"]("The answer is 7", "#### 7")
    assert lj.METRICS["contains"]("It was Paris, France", "paris; Lyon")
    assert lj.METRICS["choice"]("B) because", "B") and not lj.METRICS["exact"]("a ", "b")
    d = lj.sample_diversity(["a b", "a b", "c d"], gold="a b")
    assert d["distinct_answers"] == pytest.approx(2 / 3) and d["acc_sample"] == pytest.approx(2 / 3)
