"""Your own task and model: rows in memory, custom column names, a custom metric, full fine-tuning."""
from llm_jepa import JepaTrainer, TrainConfig, evaluate, load_rows, load_trained

train = [{"q": "2 + 2", "a": "4"}, {"q": "3 + 5", "a": "8"}]  # ... your data
test = [{"q": "1 + 6", "a": "7"}]

cfg = TrainConfig.from_preset(
    "jepa-ve",
    model="HuggingFaceTB/SmolLM2-360M-Instruct",
    question_field="q", answer_field="a", system_prompt="Answer with a number only.",
    use_lora=False, dtype="fp32",                # full fine-tuning
    lam=0.5, k_pred=2, view_format="as_user",    # any setting can be changed
    micro_batch_size=2, grad_accum=1, epochs=3, lr=2e-5,
    output_dir="runs/arith",
)
JepaTrainer(cfg, train_data=train, callbacks=[lambda rec: print("margin", rec.get("buf_margin"))]).train()

model, tok = load_trained("runs/arith")
rows = load_rows(test, question_field="q", answer_field="a", system_prompt="Answer with a number only.")
print(evaluate(model, tok, rows, metric=lambda pred, gold: pred.strip().startswith(gold))["summary"])
