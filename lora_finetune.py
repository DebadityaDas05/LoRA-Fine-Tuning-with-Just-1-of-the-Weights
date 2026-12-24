"""
Mini Project 3.8 — LoRA: Fine-Tuning with Just 1% of the Weights
Topic: Fine-Tuning Concepts Part 2
Author: Debaditya Das

Reproducible script that:
1. Loads `distilbert-base-uncased` and the `rotten_tomatoes` dataset
   (1,000 shuffled train rows, 300 shuffled test rows).
2. Wraps the model with LoRA via `get_peft_model(model, LoraConfig(...))`
   using r=8, lora_alpha=16, target_modules=['q_lin', 'v_lin'].
3. Calls `print_trainable_parameters()` and reports LoRA-only vs total trainable counts.
4. Trains for 1 epoch and evaluates test accuracy on the 300 test rows.
5. Saves the LoRA adapter and compares its disk size with the full model (~250 MB).
6. Runs predictions on the two required example sentences.
7. Runs a matching 1-epoch full fine-tuning baseline for a real measured
   comparison of memory, time, storage, and accuracy.
8. Saves `outputs/results.json` and `outputs/comparison_chart.png`.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from sklearn.metrics import accuracy_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

# ---------------------------------------------------------------------------
# Project configuration (matches Mini Project 3.8 specification exactly)
# ---------------------------------------------------------------------------
MODEL_NAME = "distilbert-base-uncased"
DATASET_NAME = "cornell-movie-review-data/rotten_tomatoes"  # official HF repo for 'rotten_tomatoes'
TRAIN_ROWS = 1_000
TEST_ROWS = 300
NUM_EPOCHS = 1
SEED = 42
MAX_LENGTH = 128

LORA_R = 8
LORA_ALPHA = 16
LORA_TARGET_MODULES = ["q_lin", "v_lin"]
LORA_DROPOUT = 0.1

EXAMPLE_SENTENCES = [
    "A heartwarming film with brilliant acting",
    "A dull and lifeless mess",
]

ID2LABEL = {0: "Negative", 1: "Positive"}
LABEL2ID = {"Negative": 0, "Positive": 1}

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"
LORA_ADAPTER_DIR = OUTPUT_DIR / "lora_adapter"
FULL_MODEL_DIR = OUTPUT_DIR / "full_model"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"
RESULTS_JSON_PATH = OUTPUT_DIR / "results.json"
CHART_PATH = OUTPUT_DIR / "comparison_chart.png"


def dir_size_bytes(path: Path) -> int:
    """Return total size in bytes of all files inside a directory."""
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def bytes_to_mb(num_bytes: int) -> float:
    return round(num_bytes / (1024 * 1024), 2)


def compute_metrics(eval_pred) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": float(accuracy_score(labels, preds))}


def predict_sentences(model, tokenizer, sentences: List[str], device: torch.device) -> List[Dict]:
    model.eval()
    results = []
    with torch.no_grad():
        for text in sentences:
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_LENGTH,
                padding=True,
            ).to(device)
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
            pred_id = int(np.argmax(probs))
            results.append(
                {
                    "text": text,
                    "predicted_label": ID2LABEL[pred_id],
                    "predicted_id": pred_id,
                    "confidence": round(float(probs[pred_id]) * 100, 2),
                    "prob_negative": round(float(probs[0]) * 100, 2),
                    "prob_positive": round(float(probs[1]) * 100, 2),
                }
            )
    return results


def cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def load_data(tokenizer):
    print(f"Loading dataset '{DATASET_NAME}' ({TRAIN_ROWS} train, {TEST_ROWS} test)...")
    dataset = load_dataset(DATASET_NAME)

    # Shuffle before selecting so both positive and negative classes are balanced
    # (rotten_tomatoes splits are ordered by label in the raw dataset).
    train_raw = dataset["train"].shuffle(seed=SEED).select(range(TRAIN_ROWS))
    test_raw = dataset["test"].shuffle(seed=SEED).select(range(TEST_ROWS))

    def tokenize_fn(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

    train_ds = train_raw.map(tokenize_fn, batched=True)
    test_ds = test_raw.map(tokenize_fn, batched=True)

    train_labels = np.array(train_raw["label"])
    test_labels = np.array(test_raw["label"])
    print(
        f"Train label balance: neg={(train_labels == 0).sum()}, pos={(train_labels == 1).sum()} | "
        f"Test label balance: neg={(test_labels == 0).sum()}, pos={(test_labels == 1).sum()}"
    )
    return train_ds, test_ds


def run_lora_experiment(tokenizer, train_ds, test_ds, data_collator, device: torch.device) -> Dict:
    print("\n" + "=" * 72)
    print("EXPERIMENT 1: LoRA Fine-Tuning (PEFT)")
    print("=" * 72)
    set_seed(SEED)
    cleanup_gpu()

    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
    )

    peft_model = get_peft_model(base_model, lora_config)
    print("\n>>> peft_model.print_trainable_parameters():")
    peft_model.print_trainable_parameters()

    total_params = sum(p.numel() for p in peft_model.parameters())
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    lora_only_params = sum(
        p.numel() for n, p in peft_model.named_parameters() if p.requires_grad and "lora_" in n
    )
    head_params = trainable_params - lora_only_params
    trainable_pct = 100.0 * trainable_params / total_params
    lora_only_pct = 100.0 * lora_only_params / total_params

    print(
        f"Breakdown -> LoRA adapters only: {lora_only_params:,} ({lora_only_pct:.2f}%) | "
        f"Classification head: {head_params:,} | "
        f"Total trainable: {trainable_params:,} / {total_params:,} ({trainable_pct:.2f}%)"
    )

    use_fp16 = torch.cuda.is_available()
    run_ckpt_dir = CHECKPOINTS_DIR / "lora"
    args = TrainingArguments(
        output_dir=str(run_ckpt_dir),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=5e-4,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=20,
        fp16=use_fp16,
        seed=SEED,
        report_to="none",
    )

    trainer = Trainer(
        model=peft_model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    train_output = trainer.train()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_time_s = round(time.perf_counter() - t0, 2)

    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else None
    )

    eval_metrics = trainer.evaluate()
    test_accuracy = round(float(eval_metrics["eval_accuracy"]) * 100, 2)
    print(f"\nLoRA Test Accuracy (300 rows, 1 epoch): {test_accuracy:.2f}%")
    print(f"LoRA Training Time: {train_time_s:.2f} s | Peak GPU Memory: {peak_mem_mb} MB")

    # Save LoRA adapter only
    if LORA_ADAPTER_DIR.exists():
        shutil.rmtree(LORA_ADAPTER_DIR)
    LORA_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(LORA_ADAPTER_DIR)

    adapter_bytes = dir_size_bytes(LORA_ADAPTER_DIR)
    adapter_mb = bytes_to_mb(adapter_bytes)
    adapter_weights_file = LORA_ADAPTER_DIR / "adapter_model.safetensors"
    adapter_weights_mb = (
        bytes_to_mb(adapter_weights_file.stat().st_size) if adapter_weights_file.exists() else adapter_mb
    )
    print(f"Saved LoRA adapter folder: {LORA_ADAPTER_DIR} ({adapter_mb:.2f} MB total, weights={adapter_weights_mb:.2f} MB)")

    # Predict example sentences using the trained PEFT model
    predictions = predict_sentences(peft_model, tokenizer, EXAMPLE_SENTENCES, device)
    print("\nLoRA Example Predictions:")
    for p in predictions:
        print(f"  '{p['text']}' -> {p['predicted_label']} ({p['confidence']:.2f}%)")

    # Verify adapter reload sanity check
    del trainer, peft_model, base_model
    cleanup_gpu()
    reloaded_base = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID
    )
    reloaded = PeftModel.from_pretrained(reloaded_base, LORA_ADAPTER_DIR).to(device)
    reloaded_preds = predict_sentences(reloaded, tokenizer, EXAMPLE_SENTENCES, device)
    assert [p["predicted_id"] for p in reloaded_preds] == [p["predicted_id"] for p in predictions], (
        "Reloaded adapter predictions did not match!"
    )
    print("Adapter reload check: PASSED (predictions match).")
    del reloaded, reloaded_base
    cleanup_gpu()

    return {
        "method": "LoRA (PEFT)",
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": round(trainable_pct, 2),
        "lora_only_params": int(lora_only_params),
        "lora_only_pct": round(lora_only_pct, 2),
        "classification_head_params": int(head_params),
        "train_time_s": train_time_s,
        "peak_gpu_memory_mb": peak_mem_mb,
        "train_loss": round(float(train_output.training_loss), 4),
        "eval_loss": round(float(eval_metrics["eval_loss"]), 4),
        "test_accuracy_pct": test_accuracy,
        "saved_size_bytes": int(adapter_bytes),
        "saved_size_mb": adapter_mb,
        "weights_file_mb": adapter_weights_mb,
        "saved_files": sorted(
            [
                {"name": f.name, "size_kb": round(f.stat().st_size / 1024, 2)}
                for f in LORA_ADAPTER_DIR.iterdir()
                if f.is_file()
            ],
            key=lambda x: x["size_kb"],
            reverse=True,
        ),
        "predictions": predictions,
    }


def run_full_finetune_experiment(tokenizer, train_ds, test_ds, data_collator, device: torch.device) -> Dict:
    print("\n" + "=" * 72)
    print("EXPERIMENT 2: Full Fine-Tuning Baseline (for comparison)")
    print("=" * 72)
    set_seed(SEED)
    cleanup_gpu()

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_pct = 100.0 * trainable_params / total_params
    print(f"trainable params: {trainable_params:,} || all params: {total_params:,} || trainable%: {trainable_pct:.2f}")

    use_fp16 = torch.cuda.is_available()
    run_ckpt_dir = CHECKPOINTS_DIR / "full"
    args = TrainingArguments(
        output_dir=str(run_ckpt_dir),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=20,
        fp16=use_fp16,
        seed=SEED,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    train_output = trainer.train()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_time_s = round(time.perf_counter() - t0, 2)

    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else None
    )

    eval_metrics = trainer.evaluate()
    test_accuracy = round(float(eval_metrics["eval_accuracy"]) * 100, 2)
    print(f"\nFull Fine-Tune Test Accuracy (300 rows, 1 epoch): {test_accuracy:.2f}%")
    print(f"Full Fine-Tune Training Time: {train_time_s:.2f} s | Peak GPU Memory: {peak_mem_mb} MB")

    # Save full model to compare exact disk size (~255 MB)
    if FULL_MODEL_DIR.exists():
        shutil.rmtree(FULL_MODEL_DIR)
    FULL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(FULL_MODEL_DIR)

    full_bytes = dir_size_bytes(FULL_MODEL_DIR)
    full_mb = bytes_to_mb(full_bytes)
    weights_file = FULL_MODEL_DIR / "model.safetensors"
    full_weights_mb = bytes_to_mb(weights_file.stat().st_size) if weights_file.exists() else full_mb
    print(f"Saved Full Model folder: {FULL_MODEL_DIR} ({full_mb:.2f} MB total, weights={full_weights_mb:.2f} MB)")

    predictions = predict_sentences(model, tokenizer, EXAMPLE_SENTENCES, device)
    print("\nFull Fine-Tune Example Predictions:")
    for p in predictions:
        print(f"  '{p['text']}' -> {p['predicted_label']} ({p['confidence']:.2f}%)")

    del trainer, model
    cleanup_gpu()

    return {
        "method": "Full Fine-Tuning",
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": round(trainable_pct, 2),
        "train_time_s": train_time_s,
        "peak_gpu_memory_mb": peak_mem_mb,
        "train_loss": round(float(train_output.training_loss), 4),
        "eval_loss": round(float(eval_metrics["eval_loss"]), 4),
        "test_accuracy_pct": test_accuracy,
        "saved_size_bytes": int(full_bytes),
        "saved_size_mb": full_mb,
        "weights_file_mb": full_weights_mb,
        "predictions": predictions,
    }


def make_comparison_chart(full_res: Dict, lora_res: Dict, out_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
        }
    )

    fig, axes = plt.subplots(1, 4, figsize=(15.2, 4.6), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    color_full = "#1E3A8A"   # Deep navy
    color_lora = "#0D9488"   # Teal
    labels = ["Full\nFine-Tune", "LoRA\n(r=8)"]

    metrics = [
        (
            "Trainable Parameters",
            [full_res["trainable_pct"], lora_res["trainable_pct"]],
            "%",
            [
                f"{full_res['trainable_pct']:.0f}%\n({full_res['trainable_params']/1e6:.1f}M)",
                f"{lora_res['trainable_pct']:.2f}%\n({lora_res['trainable_params']/1e3:.0f}K)",
            ],
            122,
        ),
        (
            "Saved Disk Size",
            [full_res["saved_size_mb"], lora_res["saved_size_mb"]],
            "MB",
            [
                f"{full_res['saved_size_mb']:.1f} MB",
                f"{lora_res['saved_size_mb']:.2f} MB",
            ],
            max(full_res["saved_size_mb"], 1) * 1.24,
        ),
        (
            "Peak GPU Memory",
            [full_res["peak_gpu_memory_mb"] or 0, lora_res["peak_gpu_memory_mb"] or 0],
            "MB",
            [
                f"{full_res['peak_gpu_memory_mb']:.0f} MB" if full_res["peak_gpu_memory_mb"] else "N/A",
                f"{lora_res['peak_gpu_memory_mb']:.0f} MB" if lora_res["peak_gpu_memory_mb"] else "N/A",
            ],
            max(full_res["peak_gpu_memory_mb"] or 1, 1) * 1.24,
        ),
        (
            "Test Accuracy (1 epoch)",
            [full_res["test_accuracy_pct"], lora_res["test_accuracy_pct"]],
            "%",
            [
                f"{full_res['test_accuracy_pct']:.1f}%",
                f"{lora_res['test_accuracy_pct']:.1f}%",
            ],
            108,
        ),
    ]

    for ax, (title, vals, unit, annots, ymax) in zip(axes, metrics):
        bars = ax.bar(labels, vals, color=[color_full, color_lora], width=0.58, zorder=3)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)
        ax.set_ylabel(unit, fontsize=9.5, color="#475569")
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", labelsize=9.5, colors="#1E293B")
        ax.tick_params(axis="y", labelsize=8.5, colors="#475569")
        for bar, txt in zip(bars, annots):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + ymax * 0.025,
                txt,
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color="#0F172A",
            )

    ratio = full_res["saved_size_bytes"] / max(lora_res["saved_size_bytes"], 1)
    fig.suptitle(
        f"Full Fine-Tuning vs LoRA on DistilBERT (rotten_tomatoes, 1,000 train / 300 test)  —  Adapter is {ratio:.0f}x Smaller",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.91])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"\nSaved comparison chart: {out_path}")


def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Using device: {device} ({device_name})")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_ds, test_ds = load_data(tokenizer)

    lora_res = run_lora_experiment(tokenizer, train_ds, test_ds, data_collator, device)
    full_res = run_full_finetune_experiment(tokenizer, train_ds, test_ds, data_collator, device)

    # Clean up empty temporary checkpoints folder
    if CHECKPOINTS_DIR.exists():
        shutil.rmtree(CHECKPOINTS_DIR, ignore_errors=True)

    size_ratio = round(full_res["saved_size_bytes"] / max(lora_res["saved_size_bytes"], 1), 1)
    size_reduction_pct = round(
        (1.0 - lora_res["saved_size_bytes"] / max(full_res["saved_size_bytes"], 1)) * 100, 2
    )
    mem_reduction_pct = (
        round(
            (1.0 - lora_res["peak_gpu_memory_mb"] / max(full_res["peak_gpu_memory_mb"], 1e-6)) * 100,
            2,
        )
        if lora_res["peak_gpu_memory_mb"] and full_res["peak_gpu_memory_mb"]
        else None
    )
    time_diff_pct = round(
        (1.0 - lora_res["train_time_s"] / max(full_res["train_time_s"], 1e-6)) * 100, 2
    )

    summary = {
        "project": {
            "id": "3.8",
            "topic": "Fine-Tuning Concepts Part 2",
            "author": "Debaditya Das",
            "title": "LoRA: Fine-Tuning with Just 1% of the Weights",
            "model": MODEL_NAME,
            "dataset": DATASET_NAME,
            "train_rows": TRAIN_ROWS,
            "test_rows": TEST_ROWS,
            "epochs": NUM_EPOCHS,
            "seed": SEED,
            "lora_config": {
                "r": LORA_R,
                "lora_alpha": LORA_ALPHA,
                "target_modules": LORA_TARGET_MODULES,
                "lora_dropout": LORA_DROPOUT,
                "task_type": "SEQ_CLS",
            },
            "device": device_name,
        },
        "lora": lora_res,
        "full_finetune": full_res,
        "comparison": {
            "size_ratio_x": size_ratio,
            "size_reduction_pct": size_reduction_pct,
            "memory_reduction_pct": mem_reduction_pct,
            "time_reduction_pct": time_diff_pct,
            "accuracy_delta_pct_pts": round(
                lora_res["test_accuracy_pct"] - full_res["test_accuracy_pct"], 2
            ),
        },
    }

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved metrics JSON: {RESULTS_JSON_PATH}")

    make_comparison_chart(full_res, lora_res, CHART_PATH)

    print("\n" + "=" * 72)
    print("FINAL SUMMARY (SHOW IN VIDEO)")
    print("=" * 72)
    print(f"Trainable Params : LoRA = {lora_res['trainable_params']:,} ({lora_res['trainable_pct']:.2f}%) | "
          f"LoRA-only = {lora_res['lora_only_params']:,} ({lora_res['lora_only_pct']:.2f}%) | "
          f"Full = {full_res['trainable_params']:,} (100.00%)")
    print(f"Test Accuracy    : LoRA = {lora_res['test_accuracy_pct']:.2f}% | Full = {full_res['test_accuracy_pct']:.2f}%")
    print(f"Saved Disk Size  : LoRA = {lora_res['saved_size_mb']:.2f} MB | Full = {full_res['saved_size_mb']:.2f} MB "
          f"({size_ratio:.1f}x smaller, -{size_reduction_pct:.2f}%)")
    print(f"Training Time    : LoRA = {lora_res['train_time_s']:.2f} s | Full = {full_res['train_time_s']:.2f} s")
    print(f"Peak GPU Memory  : LoRA = {lora_res['peak_gpu_memory_mb']} MB | Full = {full_res['peak_gpu_memory_mb']} MB")


if __name__ == "__main__":
    main()
