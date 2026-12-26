#!/usr/bin/env python3
"""Zero-shot inference pipeline.

Loads a causal LM in 4-bit quantization, runs logit-based classification
(Yes / No) on a test TSV, and computes ROC AUC + full classification metrics.
No fine-tuning, no LoRA — pure zero-shot evaluation.
"""

from __future__ import annotations

import argparse
import logging
import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import wandb
import yaml
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from unsloth import is_bfloat16_supported

# ---------------------------------------------------------------------------
# All test datasets — mirrors finetune_seqcls.py so zero-shot and fine-tuned
# runs are always evaluated on the same set of splits.
# ---------------------------------------------------------------------------
ALL_TEST_DATASETS = [
    "cardio",
    "hard_cardio",
    "MedNLI",
    "MedNLI_Cardio",
    "MedNLI_Endocrinology",
    "MedNLI_Gynecology",
    "MedNLI_Obstetrics",
    "MedNLI_Surgery",
]

MEDNLI_HELP = (
    "MedNLI is not distributed with this repository. Request credentialed access at "
    "https://physionet.org/content/mednli/ and create the files described in the "
    "'MedNLI' section of README.md."
)


def check_data_files(paths):
    """Stop with a clear message if any required data file is missing."""
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        message = "Missing data files:\n  " + "\n  ".join(missing)
        if any(os.path.basename(p).startswith("MedNLI") for p in missing):
            message += "\n" + MEDNLI_HELP
        raise SystemExit(message)


def benchmark_files(data_dir, splits):
    """Files that --test_all reads."""
    return [os.path.join(data_dir, f"{name}_{split}.tsv") for name in ALL_TEST_DATASETS for split in splits]


# ---------------------------------------------------------------------------
# Prompt template (must match training format so models that were also
# fine-tuned see a consistent input; and so zero-shot evals are comparable)
# ---------------------------------------------------------------------------
PROMPT = """Determine if the two sentences provided contradict each other:
    Sentence 1: {{sentence1}}
    Sentence 2: {{sentence2}}
    Respond with 'Yes' if they are contradicting, otherwise respond with 'No' without any further explanation.
    Answer: {{answer}}"""


# ---------------------------------------------------------------------------
# YAML / config helpers
# ---------------------------------------------------------------------------

def load_model_info(yaml_path: str) -> dict:
    yaml_path = os.path.join("yaml_model_configs", yaml_path)
    with open(yaml_path, "r") as fh:
        config = yaml.load(fh, Loader=yaml.Loader)
    return config["model_info"]


def get_model_parameters(config: dict) -> dict:
    return {
        "model_name": config["model_api_path"],
        "model_load_in_4bit": True,
        "model_max_seq_length": 512,
    }


# ---------------------------------------------------------------------------
# Model loading (4-bit, no LoRA)
# ---------------------------------------------------------------------------

def load_model(model_parameters: dict):
    def _get_hf_token():
        return (
            os.getenv("HF_TOKEN")
            or os.getenv("HUGGINGFACE_HUB_TOKEN")
            or os.getenv("HUGGINGFACE_TOKEN")
        )

    hf_token = _get_hf_token()
    hf_cache_dir = os.getenv("HF_CACHE_DIR") or None

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_parameters["model_name"], token=hf_token, cache_dir=hf_cache_dir
        )
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(
            model_parameters["model_name"],
            use_auth_token=hf_token,
            cache_dir=hf_cache_dir,
        )
    tokenizer.pad_token = tokenizer.eos_token

    preferred_dtype = torch.bfloat16 if is_bfloat16_supported() else torch.float16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=model_parameters["model_load_in_4bit"],
        bnb_4bit_compute_dtype=preferred_dtype,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        load_in_8bit_fp32_cpu_offload=True,
    )

    def _load(**extra_kwargs):
        try:
            return AutoModelForCausalLM.from_pretrained(
                model_parameters["model_name"],
                quantization_config=bnb_config,
                torch_dtype=preferred_dtype,
                device_map="auto",
                use_safetensors=False if model_parameters["model_name"] == "BioMistral/BioMistral-7B" else True,
                token=hf_token,
                cache_dir=hf_cache_dir,
                **extra_kwargs,
            )
        except TypeError:
            return AutoModelForCausalLM.from_pretrained(
                model_parameters["model_name"],
                quantization_config=bnb_config,
                torch_dtype=preferred_dtype,
                device_map="auto",
                use_safetensors=False if model_parameters["model_name"] == "BioMistral/BioMistral-7B" else True,
                use_auth_token=hf_token,
                cache_dir=hf_cache_dir,
                **extra_kwargs,
            )

    try:
        model = _load()
    except Exception as e:
        msg = str(e)
        if "InvalidHeaderDeserialization" in msg or "SafetensorError" in msg:
            print(
                "\nWarning: Corrupted safetensors shard detected. "
                "Retrying with force_download=True..."
            )
            model = _load(force_download=True)
        else:
            raise

    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# Dataset preparation (test only)
# ---------------------------------------------------------------------------

def load_test_data(path: str) -> list[dict]:
    """Load test TSV and return list of dicts with sentence1/sentence2/label_yn."""
    df = pd.read_csv(path, sep="\t", on_bad_lines="skip")

    valid_labels = ["contradiction", "non-contradiction"]
    df = df[df["label"].isin(valid_labels)].dropna(
        subset=["sentence1", "sentence2", "label"]
    )

    # Map labels to yes/no so they match model output
    df["label_yn"] = df["label"].map(
        {"contradiction": "yes", "non-contradiction": "no"}
    )

    print(f"Loaded {len(df)} test samples from {path}")
    print(f"Label distribution: {df['label_yn'].value_counts().to_dict()}")
    return df.to_dict(orient="records")


# ---------------------------------------------------------------------------
# Logit-based inference → probabilities for ROC AUC
# ---------------------------------------------------------------------------

def run_inference_logits(
    model,
    tokenizer,
    test_data: list[dict],
    batch_size: int = 8,
    threshold: float = 0.5,
    use_chat_template: bool = False,
) -> tuple[list[str], list[float]]:
    """
    Classify each sample by computing candidate label log-probs for 'Yes' and
    'No', then normalising with a 2-way softmax.  For single-token labels (the
    common case with Llama/Qwen) a single forward pass suffices.  For
    multi-token labels a teacher-forcing pass is made per label per batch.

    Returns:
        predicted_classes: list of "yes" or "no"
        predicted_probabilities: P(yes) normalised to [0,1] — suitable for ROC AUC
    """
    model.eval()
    # Works correctly with device_map="auto" (model may span multiple devices)
    device = next(model.parameters()).device

    # Candidate label strings — space-prefixed because the model sees "Answer: "
    # immediately before the label token.
    yes_label = " Yes"
    no_label  = " No"
    yes_ids = tokenizer.encode(yes_label, add_special_tokens=False)
    no_ids  = tokenizer.encode(no_label,  add_special_tokens=False)

    print("Candidate label tokenisation:")
    print(f"  '{yes_label}' → {yes_ids}  ({[tokenizer.decode([t]) for t in yes_ids]})")
    print(f"  '{no_label}'  → {no_ids}   ({[tokenizer.decode([t]) for t in no_ids]})")

    single_token_fast_path = len(yes_ids) == 1 and len(no_ids) == 1
    if not single_token_fast_path:
        print("  INFO: Multi-token labels detected — using teacher-forcing log-prob path (slower)")

    def _build_prompt(item: dict) -> str:
        s1 = str(item.get("sentence1", ""))
        s2 = str(item.get("sentence2", ""))
        if use_chat_template:
            messages = [{
                "role": "user",
                "content": (
                    "Determine if the two sentences provided contradict each other:\n"
                    f"    Sentence 1: {s1}\n"
                    f"    Sentence 2: {s2}\n"
                    "    Respond with 'Yes' if they are contradicting, "
                    "otherwise respond with 'No' without any further explanation."
                ),
            }]
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return (
            PROMPT.replace("{{sentence1}}", s1)
            .replace("{{sentence2}}", s2)
            .replace("{{answer}}", "")
            .rstrip()
        )

    def _label_logprob_teacher_forcing(
        prompt_texts: list[str],
        label_str: str,
        label_ids: list[int],
    ) -> torch.Tensor:
        """
        Compute sum of log-probs of `label_ids` given each prompt via a
        teacher-forcing forward pass.  Returns a [batch] float CPU tensor.
        """
        full_texts    = [p + label_str for p in prompt_texts]
        prompt_inputs = tokenizer(
            prompt_texts,
            add_special_tokens=False,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        full_inputs = tokenizer(
            full_texts,
            add_special_tokens=False,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        prompt_lens = prompt_inputs["attention_mask"].sum(dim=1).tolist()
        full_inputs = {k: v.to(device) for k, v in full_inputs.items()}
        with torch.no_grad():
            out    = model(**full_inputs)
            logits = out.logits.float()  # [batch, seq_len, vocab]
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        batch_lp = []
        for b, prompt_len in enumerate(prompt_lens):
            total = sum(
                log_probs[b, int(prompt_len) - 1 + i, tid].item()
                for i, tid in enumerate(label_ids)
            )
            batch_lp.append(total)
        return torch.tensor(batch_lp)

    predicted_classes: list[str] = []
    predicted_probabilities: list[float] = []
    num_samples = len(test_data)

    for i in tqdm(range(0, num_samples, batch_size), desc="Logit inference"):
        batch       = test_data[i : i + batch_size]
        batch_texts = [_build_prompt(item) for item in batch]

        if single_token_fast_path:
            inputs = tokenizer(
                batch_texts,
                add_special_tokens=False,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(device)

            with torch.no_grad():
                outputs    = model(**inputs)
                logits     = outputs.logits  # [batch, seq_len, vocab]
            last_idx   = inputs["attention_mask"].sum(dim=1) - 1
            last_logits = logits[torch.arange(logits.size(0)), last_idx, :]  # [batch, vocab]
            log_probs  = torch.nn.functional.log_softmax(last_logits.float(), dim=-1)
            lp_yes     = log_probs[:, yes_ids[0]]  # [batch]
            lp_no      = log_probs[:, no_ids[0]]   # [batch]
        else:
            lp_yes = _label_logprob_teacher_forcing(batch_texts, yes_label, yes_ids)
            lp_no  = _label_logprob_teacher_forcing(batch_texts, no_label,  no_ids)

        # 2-way softmax normalisation → P(yes)
        stacked = torch.stack([lp_no, lp_yes], dim=1).float()
        scores  = torch.softmax(stacked, dim=1)[:, 1].cpu().numpy()

        for score in scores:
            predicted_probabilities.append(float(score))
            predicted_classes.append("yes" if score > threshold else "no")

        if i % (batch_size * 10) == 0:
            torch.cuda.empty_cache()

    return predicted_classes[:num_samples], predicted_probabilities[:num_samples]


# ---------------------------------------------------------------------------
# Threshold calibration
# ---------------------------------------------------------------------------

def calibrate_threshold(
    model,
    tokenizer,
    calib_data: list[dict],
    batch_size: int,
    use_wandb: bool = True,
    use_chat_template: bool = False,
) -> float:
    """
    Find optimal classification threshold on a calibration pool by maximising
    contradiction-class (yes) F1.
    calib_data: list of dicts with keys sentence1, sentence2, label_yn.
    """
    print("\n" + "="*70)
    print("THRESHOLD CALIBRATION")
    print("="*70)

    _, probs = run_inference_logits(model, tokenizer, calib_data, batch_size=batch_size, threshold=0.5, use_chat_template=use_chat_template)
    y_true = [item["label_yn"] for item in calib_data]

    if not probs or len(set(probs)) <= 1:
        print("  Warning: All probabilities identical. Using default threshold 0.5")
        print("="*70 + "\n")
        return 0.5

    thresholds = [round(t, 2) for t in np.arange(0.05, 1.0, 0.05)]
    best_threshold = 0.5
    best_f1 = -1.0

    print(f"  {'Threshold':>10}  {'Yes-F1':>8}  {'Yes-Recall':>10}  {'Yes-Prec':>9}")
    print(f"  {'-'*44}")
    for t in thresholds:
        preds = ["yes" if p > t else "no" for p in probs]
        if len(set(preds)) < 2:
            continue
        yes_f1     = f1_score(y_true, preds, pos_label="yes", average="binary", zero_division=0)
        yes_recall = recall_score(y_true, preds, pos_label="yes", average="binary", zero_division=0)
        yes_prec   = precision_score(y_true, preds, pos_label="yes", average="binary", zero_division=0)
        marker = "  \u2190 best" if yes_f1 > best_f1 else ""
        print(f"  {t:>10.2f}  {yes_f1:>8.4f}  {yes_recall:>10.4f}  {yes_prec:>9.4f}{marker}")
        if yes_f1 > best_f1:
            best_f1 = yes_f1
            best_threshold = t

    print(f"\n  Best threshold : {best_threshold:.2f}  (yes-F1={best_f1:.4f})")
    print("="*70 + "\n")
    if use_wandb and wandb.run is not None:
        wandb.log({"calibrated_threshold": best_threshold, "val_yes_f1_at_threshold": best_f1})
    return best_threshold


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_predictions(
    y_true: list[str],
    predicted_classes: list[str],
    predicted_probabilities: list[float],
    use_wandb: bool = True,
) -> None:
    """Compute and print all metrics; log to wandb if use_wandb=True."""

    accuracy  = accuracy_score(y_true, predicted_classes)
    f1        = f1_score(y_true, predicted_classes, average="weighted")
    f2        = fbeta_score(y_true, predicted_classes, beta=2, average="weighted")
    recall    = recall_score(y_true, predicted_classes, average="weighted")
    precision = precision_score(y_true, predicted_classes, average="weighted")

    # ROC AUC — requires binary labels and probability scores
    roc_auc = None
    unique_true = set(y_true)
    if predicted_probabilities and len(unique_true) == 2 and unique_true <= {"yes", "no"}:
        y_true_binary = [1 if label == "yes" else 0 for label in y_true]
        roc_auc = roc_auc_score(y_true_binary, predicted_probabilities)
    elif not predicted_probabilities:
        print("\nWarning: No probability scores — ROC AUC cannot be computed.")
    else:
        print(f"\nWarning: ROC AUC requires binary labels (got {unique_true})")

    # Primary metric banner
    print("\n" + "=" * 70)
    if roc_auc is not None:
        print(f"  ★  ROC AUC : {roc_auc:.4f}  (primary metric, threshold-independent)")
    else:
        print("  ★  ROC AUC : N/A")
    print("=" * 70 + "\n")

    print(classification_report(y_true, predicted_classes))

    # Per-class metrics
    yes_f1        = f1_score(y_true, predicted_classes, pos_label="yes", average="binary", zero_division=0)
    yes_precision = precision_score(y_true, predicted_classes, pos_label="yes", average="binary", zero_division=0)
    yes_recall    = recall_score(y_true, predicted_classes, pos_label="yes", average="binary", zero_division=0)
    no_f1         = f1_score(y_true, predicted_classes, pos_label="no", average="binary", zero_division=0)
    no_precision  = precision_score(y_true, predicted_classes, pos_label="no", average="binary", zero_division=0)
    no_recall     = recall_score(y_true, predicted_classes, pos_label="no", average="binary", zero_division=0)

    if use_wandb and wandb.run is not None:
        wandb.log({
            "roc_auc":       roc_auc if roc_auc is not None else 0.0,
            "accuracy":      accuracy,
            "f1_score":      f1,
            "f2_score":      f2,
            "recall":        recall,
            "precision":     precision,
            "yes/f1":        yes_f1,
            "yes/precision": yes_precision,
            "yes/recall":    yes_recall,
            "no/f1":         no_f1,
            "no/precision":  no_precision,
            "no/recall":     no_recall,
        })

    ConfusionMatrixDisplay.from_predictions(y_true, predicted_classes, xticks_rotation=20)


# ---------------------------------------------------------------------------
# Save predictions
# ---------------------------------------------------------------------------

def save_predictions_to_tsv(
    test_data: list[dict],
    predicted_classes: list[str],
    predicted_probabilities: list[float],
    config: dict,
) -> str:
    os.makedirs("prediction_results", exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = config["base_model_name"].replace("/", "_")
    test_basename = os.path.basename(config["test_data"]).replace(".tsv", "")
    output_filename = (
        f"prediction_results/{model_name}_test_{test_basename}_zeroshot_{timestamp}.tsv"
    )

    print(f"Saving predictions to {output_filename}")

    with open(output_filename, "w", encoding="utf-8") as fh:
        fh.write("sentence1\tsentence2\tpredicted_label\tprob_contradiction\tgt_label\n")
        for item, pred_label, prob in zip(test_data, predicted_classes, predicted_probabilities):
            s1 = str(item.get("sentence1", "")).replace("\t", " ").replace("\n", " ")
            s2 = str(item.get("sentence2", "")).replace("\t", " ").replace("\n", " ")
            gt = item.get("label_yn", "")
            fh.write(f"{s1}\t{s2}\t{pred_label}\t{prob:.6f}\t{gt}\n")

    print(f"Saved {len(predicted_classes)} predictions to {output_filename}")
    if wandb.run is not None:
        wandb.log({"predictions_file": output_filename})

    return output_filename


# ---------------------------------------------------------------------------
# WandB setup
# ---------------------------------------------------------------------------

def setup_wandb(config: dict) -> None:
    """Single-dataset wandb run (used when --test_all is not set)."""
    test_basename = os.path.basename(config["test_data"]).replace(".tsv", "")
    run_name = (
        f"{config['base_model_name']}_zeroshot_{test_basename}_"
        + datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    wandb.init(
        project="ffm",
        name=run_name,
        group=f"zero_shot | {config['base_model_name']}",
        config=config,
        tags=["zero_shot_baseline_logits", "eval_all_splits", "final"],
    )


def setup_eval_wandb(config: dict, test_dataset: str) -> None:
    """Per-dataset wandb run used in the --test_all loop."""
    model_name = config["base_model_name"]
    run_name = (
        f"{model_name}_zeroshot_{test_dataset}_"
        + datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    wandb.init(
        project="ffm",
        name=run_name,
        group=f"zero_shot | {model_name}",
        config={**config, "eval_test_dataset": test_dataset},
        tags=["zero_shot", "zero_shot_baseline", test_dataset, "eval_all_splits", "final"],
        reinit=True,
    )


# ---------------------------------------------------------------------------
# Multi-dataset evaluation helper
# ---------------------------------------------------------------------------

SMALL_TEST_THRESHOLD = 200  # with --pool_small_test_sets, smaller test sets also include train + dev

def evaluate_on_dataset(
    config: dict,
    model,
    tokenizer,
    test_dataset: str,
    data_dir: str,
    batch_size: int,
    calib_pool_size: int = 1000,
    use_wandb: bool = True,
    use_chat_template: bool = False,
    pool_small_test_sets: bool = False,
) -> None:
    """
    Run inference + metrics for a single named dataset split.
    Zero-shot: model has seen no field data → field splits are safe to evaluate on.

    Split selection:
        default                 →  test only
        --pool_small_test_sets  →  train + dev + test if test size < SMALL_TEST_THRESHOLD
    No threshold calibration — uses threshold=0.5; ROC AUC (primary metric)
    is threshold-independent so calibration would only overfit F1 in-sample.
    """
    train_path = os.path.join(data_dir, f"{test_dataset}_train.tsv")
    dev_path   = os.path.join(data_dir, f"{test_dataset}_dev.tsv")
    test_path  = os.path.join(data_dir, f"{test_dataset}_test.tsv")

    if not os.path.exists(test_path):
        print(f"  Skipping {test_dataset}: {test_path} not found")
        return

    test_records = load_test_data(test_path)
    if not test_records:
        print(f"  Skipping {test_dataset}: no valid samples in test split")
        return

    if not pool_small_test_sets or len(test_records) >= SMALL_TEST_THRESHOLD:
        eval_records  = test_records
        train_records = []
        dev_records   = []
        pool_source   = "test"
    else:
        train_records = load_test_data(train_path) if os.path.exists(train_path) else []
        dev_records   = load_test_data(dev_path)   if os.path.exists(dev_path)   else []
        eval_records  = train_records + dev_records + test_records
        pool_source   = "train+dev+test"

    print(f"\n{'='*70}")
    print(f"EVALUATING ON: {test_dataset}")
    print(f"  test size : {len(test_records)}  →  pool = {pool_source}  "
          f"(threshold={SMALL_TEST_THRESHOLD})")
    if pool_source == "train+dev+test":
        print(f"  train={len(train_records)}, dev={len(dev_records)}, "
              f"test={len(test_records)}, total={len(eval_records)}")
    print(f"{'='*70}")

    if use_wandb and wandb.run is not None:
        wandb.log({
            "eval_pool_source": pool_source,
            "eval_n_samples": len(eval_records),
            "eval_n_train": len(train_records) if pool_source != "test" else 0,
            "eval_n_dev": len(dev_records) if pool_source != "test" else 0,
            "eval_n_test": len(test_records),
        })

    # Fixed threshold=0.5 — calibrating on the same data we evaluate would
    # overfit the threshold in-sample. ROC AUC is the primary metric anyway.
    threshold = 0.5

    # Temporarily point config at this dataset's path for save_predictions_to_tsv filename
    original_test_data = config.get("test_data")
    config["test_data"] = test_path

    predicted_classes, predicted_probabilities = run_inference_logits(
        model, tokenizer, eval_records, batch_size=batch_size, threshold=threshold,
        use_chat_template=use_chat_template,
    )

    y_true = [item["label_yn"] for item in eval_records]
    save_predictions_to_tsv(eval_records, predicted_classes, predicted_probabilities, config)
    evaluate_predictions(y_true, predicted_classes, predicted_probabilities, use_wandb=use_wandb)

    config["test_data"] = original_test_data


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot contradiction detection")
    parser.add_argument(
        "--yaml",
        type=str,
        default="qwen2.5-7B-Instruct-bnb-4bit.yaml",
        help="Model YAML config file (inside yaml_model_configs/)",
    )
    parser.add_argument(
        "--test_data",
        type=str,
        default=None,
        help="Path to a single test TSV. Required unless --test_all is set.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="../data/field_data",
        help="Base directory for field data (used with --test_all).",
    )
    parser.add_argument(
        "--test_all",
        action="store_true",
        help="Evaluate on all datasets in ALL_TEST_DATASETS (one wandb run per dataset).",
    )
    parser.add_argument(
        "--pool_small_test_sets",
        action="store_true",
        help="With --test_all, add the train and dev splits for benchmarks with fewer than 200 test pairs.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Decision threshold on normalised P(yes) score (single-dataset mode only; --test_all calibrates per dataset)",
    )
    parser.add_argument(
        "--calib_pool_size",
        type=int,
        default=1000,
        help="Max samples for threshold calibration in --test_all mode. Uses train+dev (model has seen no field data).",
    )
    parser.add_argument(
        "--use_chat_template",
        action="store_true",
        help="Use the tokenizer chat template instead of the raw PROMPT string "
             "(recommended for pure instruct models like Llama-3-Instruct, Qwen-Instruct).",
    )
    parser.add_argument(
        "--no_wandb",
        action="store_true",
        help="Disable wandb logging",
    )

    args = parser.parse_args()

    if not args.test_all and args.test_data is None:
        parser.error("--test_data is required unless --test_all is set")

    splits = ["train", "dev", "test"] if args.pool_small_test_sets else ["test"]
    check_data_files(benchmark_files(args.data_dir, splits) if args.test_all else [args.test_data])

    config = load_model_info(args.yaml)
    config["zero_shot"] = True
    config["data_dir"] = args.data_dir
    if args.test_data:
        config["test_data"] = args.test_data

    use_wandb = not args.no_wandb

    # Load model once — shared across all dataset evaluations
    model_parameters = get_model_parameters(config)
    model, tokenizer = load_model(model_parameters)

    if args.test_all:
        # One wandb run per dataset, model loaded once
        for test_dataset in ALL_TEST_DATASETS:
            if use_wandb:
                setup_eval_wandb(config, test_dataset)
            evaluate_on_dataset(
                config, model, tokenizer, test_dataset,
                data_dir=args.data_dir,
                batch_size=args.batch_size,
                calib_pool_size=args.calib_pool_size,
                use_wandb=use_wandb,
                use_chat_template=args.use_chat_template,
                pool_small_test_sets=args.pool_small_test_sets,
            )
            if use_wandb and wandb.run is not None:
                wandb.finish()
    else:
        # Single-dataset flow
        if use_wandb:
            setup_wandb(config)

        test_data = load_test_data(args.test_data)
        predicted_classes, predicted_probabilities = run_inference_logits(
            model, tokenizer, test_data,
            batch_size=args.batch_size,
            threshold=args.threshold,
            use_chat_template=args.use_chat_template,
        )
        y_true = [item["label_yn"] for item in test_data]
        save_predictions_to_tsv(test_data, predicted_classes, predicted_probabilities, config)
        evaluate_predictions(y_true, predicted_classes, predicted_probabilities, use_wandb=use_wandb)

        if use_wandb and wandb.run is not None:
            wandb.finish()


if __name__ == "__main__":
    main()

