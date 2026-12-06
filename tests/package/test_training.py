"""End-to-end tests on a tiny random model (CPU): every preset trains, saves, reloads, generates and is diagnosed."""
import json
import os

import pytest
import torch

import llm_jepa as lj
from llm_jepa import data as D
from llm_jepa.modeling import load_for_training, resolve_device
from llm_jepa.objective import Objective

SMALL = dict(micro_batch_size=4, grad_accum=2, epochs=1, max_steps=3, log_every=1, lr=1e-3, dtype="fp32",
             device="cpu", gradient_checkpointing=False, verbose=False, lora_rank=4, vic_bank=16, diag_bank=16)


@pytest.mark.parametrize("preset", lj.preset_names())
def test_every_preset_trains(preset, tiny_model_dir, train_file, tmp_path):
    out = str(tmp_path / preset)
    extra = {"predictor_hidden": 16} if lj.PRESETS[preset]["settings"].get("predictor_hidden") else {}
    cfg = lj.TrainConfig.from_preset(preset, model=tiny_model_dir, train_file=train_file, output_dir=out,
                                     **SMALL, **extra)
    seen = []
    res = lj.JepaTrainer(cfg, callbacks=[seen.append]).train()
    assert res["steps"] == 3 and len(seen) == 3
    assert all(torch.isfinite(torch.tensor(r["lm_loss"])) for r in seen)
    if preset != "sft":
        assert "jepa_loss" in seen[-1] and "buf_margin" in seen[-1]
    for f in ("llm_jepa_config.json", "train_log.jsonl", "result.json", "final/adapter_config.json"):
        assert os.path.exists(os.path.join(out, f)), f
    assert os.path.exists(os.path.join(out, "final", "predictor.pt")) == bool(extra)

    model, tok = lj.load_trained(out, device="cpu")
    rows = lj.load_rows(train_file, limit=6)
    rep = lj.evaluate(model, tok, rows, max_new_tokens=4)
    assert rep["summary"]["n"] == 6
    if preset != "sft":
        u, a = lj.embed_pairs(model, tok, rows, k_pred=1)
        assert u.shape == a.shape == (6, 32)
        assert "gates" in lj.collapse_report(u, a)


def test_output_dir_is_protected(tiny_model_dir, train_file, tmp_path):
    out = tmp_path / "busy"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    cfg = lj.TrainConfig.from_preset("sft", model=tiny_model_dir, train_file=train_file, output_dir=str(out), **SMALL)
    with pytest.raises(FileExistsError):
        lj.JepaTrainer(cfg).train()


def test_full_finetune_and_rows_in_memory(tiny_model_dir, rows, tmp_path):
    out = str(tmp_path / "full")
    plain = [{"question": r["messages"][1]["content"], "answer": r["messages"][2]["content"]} for r in rows]
    cfg = lj.TrainConfig.from_preset("jepa-vicreg", model=tiny_model_dir, output_dir=out, use_lora=False,
                                     view_format="as_user", system_prompt="Answer.", **SMALL)
    lj.JepaTrainer(cfg, train_data=plain).train()
    assert os.path.exists(os.path.join(out, "final", "config.json"))
    model, tok = lj.load_trained(out, device="cpu")
    assert lj.generate(model, tok, lj.load_rows(plain[:2]), max_new_tokens=3)


def test_diversity_sampling(tiny_model_dir, rows):
    model, tok = lj.load_trained(tiny_model_dir, device="cpu")
    rep = lj.diversity(model, tok, lj.load_rows(rows), n_samples=3, n_prompts=4, max_new_tokens=4, batch_size=6)
    assert rep["summary"]["n_prompts"] == 4 and len(rep["items"][0]["samples"]) == 3


def test_gradient_accumulation_is_exact(tiny_model_dir, rows):
    """Two micro-batches of 2 give the same gradient as one batch of 4 (LM + JEPA + VICReg with no bank)."""
    cfg = lj.TrainConfig.from_preset("jepa-vicreg", model=tiny_model_dir, use_lora=True, lora_rank=4,
                                     dtype="fp32", gradient_checkpointing=False, vic_bank=0, lora_dropout=0.0)
    dev = resolve_device("cpu")
    model, tok = load_for_training(cfg, dev, torch.float32)
    model.eval()  # no dropout, so the two runs are deterministic
    cfg = cfg.replace(lam_vic=0.0, lam_cov=0.0)  # VICReg is a batch statistic, not a sum over rows
    exs = [D.build_example(tok, D.normalise_row(r), 1, 512, True) for r in rows[:4]]
    big = D.collate(exs, tok.pad_token_id)
    small = [D.collate(exs[:2], tok.pad_token_id), D.collate(exs[2:], tok.pad_token_id)]

    def grads(batches):
        obj = Objective(cfg, model, dev)
        nt, ns = D.window_sizes(batches)
        model.zero_grad()
        for b in batches:
            loss, _ = obj.micro_step(model, b, 1.0, nt, ns, dev)
            loss.backward()
        return torch.cat([p.grad.flatten() for p in obj.trainable])

    g1, g2 = grads([big]), grads(small)
    assert torch.allclose(g1, g2, atol=1e-5, rtol=1e-4)


def test_cli_train_eval_diagnose(tiny_model_dir, train_file, tmp_path, capsys):
    from llm_jepa.cli import main
    out = str(tmp_path / "cli_run")
    main(["train", "--preset", "llm-jepa", "--model", tiny_model_dir, "--train-file", train_file, "--output-dir", out,
          "--max-steps", "2", "--micro-batch-size", "4", "--grad-accum", "1", "--device", "cpu",
          "--no-gradient-checkpointing", "--no-verbose", "--lora-rank", "4"])
    assert json.load(open(os.path.join(out, "result.json")))["steps"] == 2
    main(["eval", "--run", out, "--data", train_file, "--max-examples", "4", "--max-new-tokens", "3",
          "--out", str(tmp_path / "ev.json"), "--device", "cpu"])
    assert json.load(open(tmp_path / "ev.json"))["summary"]["n"] == 4
    main(["diagnose", "--run", out, "--data", train_file, "--max-examples", "8", "--device", "cpu",
          "--out", str(tmp_path / "dg.json")])
    assert "margin" in json.load(open(tmp_path / "dg.json"))
    main(["init-config", "--preset", "jepa-ve", "-o", str(tmp_path / "c.yaml")])
    assert lj.TrainConfig.load(str(tmp_path / "c.yaml")).ema_momentum == 0.996
