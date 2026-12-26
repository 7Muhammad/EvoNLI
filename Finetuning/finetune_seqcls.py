"""
finetune_seqcls.py
==================
Sequence-classification variant of finetune_foundation_models.py.

Key differences:
  - AutoModelForSequenceClassification instead of AutoModelForCausalLM
    → adds a 2-class linear head (model.score) on top of the backbone
  - LoRA task_type=TaskType.SEQ_CLS + modules_to_save=["score"]
    → the classification head is trainable and saved with the adapter
  - tokenize_dataset() instead of format_dataset()
    → no prompt template; input is "Sentence 1: ...\nSentence 2: ..."
    → labels are integers: 1=contradiction, 0=non-contradiction
  - Standard Trainer instead of SFTTrainer
  - run_inference_seqcls() reads logits[:, 1] directly — no Yes/No token lookup
  - Ground truth comes from the label column, not text parsing
  - metric_for_best_model = "eval_roc_auc", greater_is_better = True

Everything else (data pipeline, WandB, CLI args, threshold calibration,
class-weight logic, clean_run, etc.) is identical to finetune_foundation_models.py.
"""

import torch
import shutil
import pandas as pd
from datasets import Dataset, DatasetDict
from unsloth import is_bfloat16_supported
from transformers import (
    TrainingArguments,
    EarlyStoppingCallback,
    AutoModel,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    DataCollatorWithPadding,
)
from transformers.modeling_outputs import SequenceClassifierOutput
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    precision_score,
    roc_auc_score,
    classification_report,
    fbeta_score,
    ConfusionMatrixDisplay,
)
from tqdm import tqdm
import argparse
import yaml, logging, json
import os
from peft import LoraConfig, get_peft_model, TaskType
from datetime import datetime
import wandb
import uuid
import random
import numpy as np

# Determine the environment (default to 'production')
DESIRED_SIZE = 9300
env = os.getenv("APP_ENV", "production")

# All test datasets — hardcoded, covers every split in data/field_data/
ALL_TEST_DATASETS = [
    "cardio",
    "hard_cardio",
    "MedNLI",
    "MedNLI_Cardio",
    "MedNLI_Endocrinology",
    # "MedNLI_gastroenterology",
    "MedNLI_Gynecology",
    # "MedNLI_hematology",
    # "MedNLI_nephrology",
    # "MedNLI_neurology",
    "MedNLI_Obstetrics",
    # "MedNLI_oncology",
    # "MedNLI_pulmonology",
    "MedNLI_Surgery",
    # "MedNLI_urology",
]

# Label mapping — consistent throughout the script
# class 0 = non-contradiction ("no"), class 1 = contradiction ("yes")
ID2LABEL = {0: "non-contradiction", 1: "contradiction"}
LABEL2ID = {"non-contradiction": 0, "contradiction": 1}

if env == "testing":
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
else:
    logging.basicConfig(level=logging.CRITICAL)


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


def get_device_map(model):
    device_map = {}
    for name, param in model.named_parameters():
        device = str(param.device)
        device_map.setdefault(device, []).append(name)
    return device_map


def load_model_info(yaml_path):
    yaml_path = f"yaml_model_configs/{yaml_path}"
    with open(yaml_path, "r") as ymlfile:
        config = yaml.load(ymlfile, Loader=yaml.Loader)
    return config["model_info"]


class DecoderBackboneForSequenceClassification(torch.nn.Module):
    """
    Wraps a decoder-only backbone (loaded with BnB 4-bit) and adds a linear
    classification head AFTER loading, avoiding the meta-tensor crash that
    occurs when AutoModelForSequenceClassification creates score.weight while
    Accelerate dispatch is active.
    """
    def __init__(self, backbone, tokenizer, num_labels=2):
        super().__init__()
        self.backbone = backbone
        self.config = backbone.config
        self.config.num_labels = num_labels
        self.config.id2label = ID2LABEL
        self.config.label2id = LABEL2ID
        self.config.problem_type = "single_label_classification"
        self.config.pad_token_id = tokenizer.pad_token_id

        hidden_size = self.config.hidden_size

        # Place the head on the same device/dtype as the backbone
        device = next(p.device for p in backbone.parameters() if not p.is_meta)
        dtype = next(
            (p.dtype for p in backbone.parameters() if p.is_floating_point() and not p.is_meta),
            torch.float16,
        )

        self.score = torch.nn.Linear(hidden_size, num_labels, bias=False)
        # Keep the head in FP32 — trainable FP16 parameters crash AMP's GradScaler.
        self.score.to(device=device, dtype=torch.float32)
        torch.nn.init.normal_(self.score.weight, std=0.002)

    def forward(self, input_ids=None, attention_mask=None, labels=None, num_items_in_batch=None, **kwargs):
        # PEFT/Trainer may pass these in kwargs; pop them to avoid duplicate keyword args.
        kwargs.pop("output_hidden_states", None)
        kwargs.pop("return_dict", None)
        kwargs.pop("labels", None)
        kwargs.pop("num_items_in_batch", None)

        # FastLanguageModel (Unsloth) wraps a CausalLM which returns CausalLMOutputWithPast
        # (has `logits`, not `last_hidden_state`). Use the inner base model to get hidden states.
        base_model = self.backbone.model if hasattr(self.backbone, "model") else self.backbone

        outputs = base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state  # [batch, seq_len, hidden]

        # tokenizer.padding_side = "left", so the last position is always the last real token.
        pooled = hidden_states[:, -1, :].to(self.score.weight.dtype)  # [batch, hidden]

        logits = self.score(pooled)  # [batch, num_labels]

        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            loss_fct = torch.nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.config.num_labels), labels.view(-1))

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=None,
            attentions=None,
        )


def get_model_parameters(config):
    logging.debug(f"model name is {config['model_api_path']}")
    return {
        "model_name": config["model_api_path"],
        "model_dtype": None,
        "model_load_in_4bit": True,
        "model_max_seq_length": 512,
        "llm_int8_enable_fp32_cpu_offload": False,
    }


def load_model(model_parameters):
    def _get_hf_token():
        return (
            os.getenv("HF_TOKEN")
            or os.getenv("HUGGINGFACE_HUB_TOKEN")
            or os.getenv("HUGGINGFACE_TOKEN")
        )

    hf_token = _get_hf_token()
    hf_cache_dir = os.getenv("HF_CACHE_DIR") or None
    model_name = model_parameters["model_name"]

    # Unsloth dynamic 4-bit models (names containing "unsloth-bnb-4bit") must be
    # loaded via FastLanguageModel — they use a custom format incompatible with
    # AutoModel + BitsAndBytesConfig, which triggers dispatch_model / meta-tensor crashes.
    is_unsloth_dynamic = "unsloth-bnb-4bit" in model_name

    if is_unsloth_dynamic:
        print(f"Detected Unsloth dynamic 4-bit model — using FastLanguageModel: {model_name}")

        # Unsloth bug workaround: assert_same_tokenization crashes when the slow
        # tokenizer is unavailable (returns False instead of a tokenizer object).
        # Patch it to skip the check gracefully.
        try:
            import unsloth.tokenizer_utils as _tu
            _orig_assert = _tu.assert_same_tokenization
            def _safe_assert(slow, fast):
                if not hasattr(slow, "all_special_tokens"):
                    return True
                return _orig_assert(slow, fast)
            _tu.assert_same_tokenization = _safe_assert
        except Exception as _patch_err:
            print(f"Could not patch Unsloth tokenizer_utils: {_patch_err}")

        from unsloth import FastLanguageModel
        backbone, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=model_parameters["model_max_seq_length"],
            dtype=torch.bfloat16 if is_bfloat16_supported() else torch.float16,
            load_in_4bit=True,
            token=hf_token,
            cache_dir=hf_cache_dir,
        )

    else:
        print(f"Loading standard BnB model with AutoModel: {model_name}")

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, token=hf_token, cache_dir=hf_cache_dir
            )
        except TypeError:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, use_auth_token=hf_token, cache_dir=hf_cache_dir
            )

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=model_parameters["model_load_in_4bit"],
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

        def _load_backbone(**extra_kwargs):
            try:
                return AutoModel.from_pretrained(
                    model_name,
                    quantization_config=bnb_config,
                    use_safetensors=False if model_name == "BioMistral/BioMistral-7B" else True,
                    token=hf_token,
                    cache_dir=hf_cache_dir,
                    **extra_kwargs,
                )
            except TypeError:
                return AutoModel.from_pretrained(
                    model_name,
                    quantization_config=bnb_config,
                    use_safetensors=False if model_name == "BioMistral/BioMistral-7B" else True,
                    use_auth_token=hf_token,
                    cache_dir=hf_cache_dir,
                    **extra_kwargs,
                )

        try:
            backbone = _load_backbone()
        except Exception as e:
            msg = str(e)
            if "InvalidHeaderDeserialization" in msg or "SafetensorError" in msg:
                print("Warning: Corrupted safetensors shard detected. Retrying with force_download=True...")
                backbone = _load_backbone(force_download=True)
            else:
                raise

    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Verify no parameters are still on the meta device
    meta_params = [name for name, param in backbone.named_parameters() if param.is_meta]
    if meta_params:
        print("Parameters still on meta device:")
        for name in meta_params[:50]:
            print(f"  {name}")
        raise RuntimeError(f"{len(meta_params)} parameters are still meta tensors after loading")

    # Wrap backbone + classification head (created AFTER BnB dispatch completes)
    model = DecoderBackboneForSequenceClassification(
        backbone=backbone,
        tokenizer=tokenizer,
        num_labels=2,
    )
    print(f"Classification head: {model.score}")

    return model, tokenizer


def use_bio_profile(config):
    """Return True if --training_profile bio was chosen. The default is the paper's fine-tuning table."""
    return config.get("training_profile") == "bio"


def get_lora_parameters(model, config):
    target_modules = find_lora_target_modules(model, config)
    random_seed = config.get("random_seed", 42)

    bio_model = use_bio_profile(config)

    if bio_model:
        # Bio profile: fixed lightweight LoRA on attention projections only.
        lora_parameters = {
            "lora_r": 4,
            "target_modules": ["q_proj", "v_proj"],
            "lora_alpha": 8,
            "lora_dropout": 0.20,
            "lora_bias": "none",
            "lora_random_state": random_seed,
        }
        print("LoRA config: BIO (r=4, alpha=8, dropout=0.20, q_proj+v_proj)")
    else:
        # Default: standard LoRA for general-purpose instruct models.
        lora_parameters = {
            "lora_r": 16,
            "target_modules": target_modules,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "lora_bias": "none",
            "lora_random_state": random_seed,
        }
        print("LoRA config: DEFAULT (r=16, alpha=32)")

    config.update(lora_parameters)
    return lora_parameters


def apply_lora(model, lora_parameters):
    # Our custom wrapper always has 'score' as the classification head.
    # Pass a fresh list so PEFT's in-place augmentation (TaskType.SEQ_CLS adds
    # 'classifier'/'score') doesn't corrupt our variable.
    modules_to_save = ["score"]

    lora_config = LoraConfig(
        r=lora_parameters["lora_r"],
        lora_alpha=lora_parameters["lora_alpha"],
        target_modules=lora_parameters["target_modules"],
        lora_dropout=lora_parameters["lora_dropout"],
        bias=lora_parameters["lora_bias"],
        task_type=TaskType.SEQ_CLS,
        modules_to_save=modules_to_save,
    )

    model = get_peft_model(model, lora_config)
    print(f"LoRA applied. modules_to_save: {lora_config.modules_to_save}")
    return model


def set_all_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TRANSFORMERS_SEED"] = str(seed)
    print(f"All random seeds set to {seed}")


def filter_valid_labels(
    df, label_column="label", valid_labels=["contradiction", "non-contradiction"]
):
    if df.empty:
        return df

    original_size = len(df)
    df_filtered = df[df[label_column].isin(valid_labels)]
    filtered_size = len(df_filtered)

    if original_size != filtered_size:
        print(f"Filtered dataset from {original_size} to {filtered_size} samples")
        print(f"Removed {original_size - filtered_size} samples with invalid labels")

    print(
        f"Label distribution after filtering: {df_filtered[label_column].value_counts().to_dict()}"
    )
    return df_filtered


def balance_dataset(train_df, label_column="label", random_seed=42, strategy="none"):
    if not train_df.empty and strategy != "none":
        print(f"Balancing training dataset classes using {strategy}...")

        valid_classes = ["contradiction", "non-contradiction"]
        train_df = train_df[train_df[label_column].isin(valid_classes)]

        if train_df.empty:
            print("Warning: No valid samples after filtering!")
            return train_df

        class_counts = train_df[label_column].value_counts()
        print(f"Original class distribution: {class_counts.to_dict()}")

        min_class_count = class_counts.min()
        max_class_count = class_counts.max()

        balanced_dfs = []
        if strategy == "downsample":
            for label, count in class_counts.items():
                class_df = train_df[train_df[label_column] == label]
                if count > min_class_count:
                    class_df = class_df.sample(min_class_count, random_state=random_seed)
                balanced_dfs.append(class_df)
        elif strategy == "oversample":
            for label, count in class_counts.items():
                class_df = train_df[train_df[label_column] == label]
                if count < max_class_count:
                    class_df = class_df.sample(max_class_count, replace=True, random_state=random_seed)
                balanced_dfs.append(class_df)

        train_df = pd.concat(balanced_dfs, ignore_index=True)
        print(f"Balanced class distribution: {train_df[label_column].value_counts().to_dict()}")
        print(f"Training samples after balancing: {len(train_df)}")
    else:
        print(f"No balancing applied (strategy={strategy}). Using class weights for imbalance handling.")
        print(f"Dataset class distribution: {train_df[label_column].value_counts().to_dict()}")

    return train_df


def shuffle_sentence_order(
    df,
    sentence1_column="sentence1",
    sentence2_column="sentence2",
    label_column="label",
    random_seed=42,
):
    if df.empty:
        return df

    df_copy = df.copy()
    np.random.seed(random_seed)

    swap_mask = np.random.choice([True, False], size=len(df_copy))

    temp_sentence1 = df_copy.loc[swap_mask, sentence1_column].copy()
    df_copy.loc[swap_mask, sentence1_column] = df_copy.loc[swap_mask, sentence2_column]
    df_copy.loc[swap_mask, sentence2_column] = temp_sentence1

    print(f"Shuffled sentence order for {swap_mask.sum()} out of {len(df_copy)} samples")
    return df_copy


def prepare_dataset(
    config,
    sentence1_column="sentence1",
    sentence2_column="sentence2",
    label_column="label",
):
    train_dfs = []
    val_dfs = []
    random_seed = config.get("random_seed", 42)
    valid_labels = ["contradiction", "non-contradiction"]

    if config["method"] or config["all"]:
        method_df = pd.read_csv(
            config["method_data"],
            sep="\t",
            on_bad_lines="skip",
            usecols=["sentence1", "sentence2", "label"],
        )

        method_df = filter_valid_labels(method_df, label_column, valid_labels)
        method_df = shuffle_sentence_order(
            method_df, sentence1_column, sentence2_column, label_column, random_seed
        )
        method_df = balance_dataset(
            method_df, label_column=label_column, random_seed=random_seed, strategy="none"
        )

        if len(method_df) > DESIRED_SIZE:
            method_df = method_df.sample(n=DESIRED_SIZE, random_state=random_seed).reset_index(drop=True)

        if not method_df.empty:
            if config.get("test_on_train", False):
                print(f"Overfitting mode: Using 100% of method data ({len(method_df)} samples) for training (no split)")
                train_dfs.append(method_df)
                val_sample_size = min(50, len(method_df) // 5)
                val_dfs.append(method_df.sample(n=val_sample_size, random_state=random_seed))
            else:
                train_df, val_df = train_test_split(
                    method_df,
                    test_size=0.2,
                    random_state=random_seed,
                    stratify=method_df[label_column],
                )
                train_dfs.append(train_df)
                val_dfs.append(val_df)

    if config["field"] or config["all"]:
        field_df = pd.read_csv(
            config["field_train_data"],
            sep="\t",
            on_bad_lines="skip",
            usecols=["sentence1", "sentence2", "label"],
        )

        field_df = filter_valid_labels(field_df, label_column, valid_labels)

        if "mednli" in config["field_train_data"].lower() or config["low_field_data"]:
            field_df = (
                field_df.groupby(label_column, group_keys=False)
                .apply(lambda x: x.sample(min(len(x), 50), random_state=random_seed))
                .reset_index(drop=True)
            )

        train_dfs.append(field_df)

        field_val_df = pd.read_csv(
            config["field_dev_data"],
            sep="\t",
            on_bad_lines="skip",
            usecols=["sentence1", "sentence2", "label"],
        )
        field_val_df = filter_valid_labels(field_val_df, label_column, valid_labels)
        val_dfs.append(field_val_df)

    train_df = pd.concat(train_dfs, ignore_index=True) if train_dfs else pd.DataFrame()
    val_df = pd.concat(val_dfs, ignore_index=True) if val_dfs else pd.DataFrame()

    if not train_df.empty and not val_df.empty:
        total_samples = len(train_df) + len(val_df)
        target_val_size = int(total_samples * 0.2)

        if len(val_df) > target_val_size and 'cardio' not in config["field_dev_data"].lower():
            print(f"Validation set too large ({len(val_df)}), sampling down to {target_val_size}")
            val_df = val_df.sample(n=target_val_size, random_state=random_seed)

        print(f"Final train size: {len(train_df)}, val size: {len(val_df)}")

    test_df = pd.read_csv(config["test_data"], sep="\t", on_bad_lines="skip")
    test_df = filter_valid_labels(test_df, label_column, valid_labels)

    train_df = train_df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    val_df = val_df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    test_df = test_df.sample(frac=1, random_state=random_seed).reset_index(drop=True)

    train_df.dropna(inplace=True)
    val_df.dropna(inplace=True)
    test_df.dropna(inplace=True)

    if not train_df.empty:
        class_weights, auto_should_use, imbalance_ratio, decision_reason = calculate_class_weights(train_df, label_column)
        config["class_weights"] = class_weights
        config["imbalance_ratio"] = imbalance_ratio
        config["auto_class_weights_decision"] = auto_should_use
        config["class_weights_decision_reason"] = decision_reason
    else:
        config["class_weights"] = None
        config["imbalance_ratio"] = None
        config["auto_class_weights_decision"] = False
        config["class_weights_decision_reason"] = "No training data"

    required_columns = {sentence1_column, sentence2_column, label_column}

    def safe_convert_to_dataset(df, name):
        if df.empty:
            print(f"Warning: {name} dataset is empty! Creating dummy dataset.")
            return Dataset.from_dict({col: ["dummy"] for col in required_columns})

        missing_columns = required_columns - set(df.columns)
        if missing_columns:
            raise ValueError(
                f"Error in {name} dataset! Missing columns: {', '.join(missing_columns)}."
            )
        return Dataset.from_pandas(df)

    train_dataset = safe_convert_to_dataset(train_df, "train")
    val_dataset = safe_convert_to_dataset(val_df, "validation")
    test_dataset = safe_convert_to_dataset(test_df, "test")

    config["train_size"] = len(train_dataset)
    config["val_size"] = len(val_dataset)
    config["test_size"] = len(test_dataset)

    print(f"Final dataset sizes:")
    print(f"train size: {config['train_size']} - val size {config['val_size']} - test size {config['test_size']}")

    return DatasetDict(
        {"train": train_dataset, "validation": val_dataset, "test": test_dataset}
    )


def tokenize_dataset(dataset, tokenizer, max_length=512):
    """
    Tokenize sentence pairs for sequence classification.
    No prompt template — just concatenate the two sentences.
    Adds integer 'labels' column: 1=contradiction, 0=non-contradiction.
    """
    def tokenize_fn(examples):
        texts = [
            f"Sentence 1: {s1}\nSentence 2: {s2}"
            for s1, s2 in zip(examples["sentence1"], examples["sentence2"])
        ]
        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,  # DataCollatorWithPadding handles batch-level padding
        )
        tokenized["labels"] = [
            LABEL2ID.get(label, 0) for label in examples["label"]
        ]
        return tokenized

    return dataset.map(tokenize_fn, batched=True, remove_columns=["sentence1", "sentence2", "label"])


def get_training_arguments(config):
    # Generate descriptive run_id: {model}_{mode}_{timestamp}_{uuid}
    model_name = config.get("base_model_name", "model").split("/")[-1].split("-")[0].lower()  # e.g., "qwen", "phi", "mistral"
    mode = "method" if config.get("method") else "field" if config.get("field") else "all" if config.get("all") else "zero"
    field_dataset = config.get("field_dataset", "cardio") if config.get("field") or config.get("all") else ""
    timestamp = datetime.now().strftime("%Y%m%d-%H%M")
    random_uuid = str(uuid.uuid4())[:6]
    
    # Build run_id: qwen_method_20260511-1405_abc123 or phi_field_cardio_20260511-1405_xyz789
    if field_dataset and mode != "method":
        run_id = f"{model_name}_{mode}_{field_dataset}_{timestamp}_{random_uuid}"
    else:
        run_id = f"{model_name}_{mode}_{timestamp}_{random_uuid}"
    
    output_dir = f"saved_outputs/run_{run_id}"
    random_seed = config.get("random_seed", 42)

    total_batch_size = config["train_batch_size"] * 8
    steps_per_epoch = max(1, config["train_size"] // total_batch_size)

    if steps_per_epoch < 100:
        eval_steps = max(5, steps_per_epoch // 4)
    elif steps_per_epoch < 400:
        eval_steps = max(25, steps_per_epoch // 4)
    else:
        eval_steps = max(100, steps_per_epoch // 3)

    bio_model = use_bio_profile(config)

    if bio_model:
        # Bio profile: LoRA on q_proj+v_proj, 8-bit AdamW, lower LR.
        optim          = "adamw_8bit"
        learning_rate  = 5e-5
        weight_decay   = 0.01
        warmup_ratio   = 0.05
        max_grad_norm  = 1.0
        num_epochs     = 3
        print("Training config: BIO (lr=5e-5, adamw_8bit, epochs=3)")
    else:
        # Default: LoRA fine-tuning of a 4-bit quantised instruct model.
        optim          = "adamw_8bit"
        learning_rate  = 2e-5
        weight_decay   = 0.01
        warmup_ratio   = 0.05
        max_grad_norm  = 0.0
        num_epochs     = config["num_epochs"]
        print("Training config: DEFAULT (LoRA, lr=2e-5, adamw_8bit)")

    training_arguments = {
        "eval_strategy": "steps",
        "eval_steps": eval_steps,
        "logging_strategy": "steps",
        "logging_steps": min(50, eval_steps // 2),
        "save_strategy": ("no" if config["zero_shot"] else "steps"),
        "save_steps": eval_steps,
        "per_device_train_batch_size": config["train_batch_size"],
        "per_device_eval_batch_size": config["eval_batch_size"],
        "gradient_accumulation_steps": 8,
        "num_train_epochs": num_epochs,
        "optim": optim,
        "fp16": False,
        "bf16": is_bfloat16_supported(),
        "max_grad_norm": max_grad_norm,
        "warmup_ratio": warmup_ratio,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "weight_decay": weight_decay,
        "seed": random_seed,
        "data_seed": random_seed,
        "output_dir": output_dir,
        "report_to": "wandb",
        "run_name": "seqcls-trainer-wandb",
        # ROC AUC is the primary metric — higher is better
        # When overfit_check is on, eval_dataset is a dict so the key becomes eval_val_roc_auc
        "metric_for_best_model": "eval_val_roc_auc" if config.get("overfit_check") else "eval_roc_auc",
        "greater_is_better": True,
        "load_best_model_at_end": False if config["zero_shot"] else True,
        "remove_unused_columns": True,  # Remove sentence1/sentence2/label after tokenization
    }
    if not config["zero_shot"]:
        training_arguments["save_total_limit"] = 2

    print(f"Dataset size: {config['train_size']} samples")
    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Evaluating every {eval_steps} steps (~4 times per epoch)")

    config["eval_steps"] = eval_steps
    config.update(training_arguments)
    config["run_id"] = run_id
    return training_arguments


def get_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def calculate_class_weights(train_df, label_column="label"):
    from sklearn.utils.class_weight import compute_class_weight

    classes = train_df[label_column].unique()
    weights = compute_class_weight('balanced', classes=classes, y=train_df[label_column])

    label_counts = train_df[label_column].value_counts()
    majority_count = label_counts.max()
    minority_count = label_counts.min()
    imbalance_ratio = majority_count / minority_count

    DAMPENING_FACTOR = 0.5
    weight_dict = {}
    for cls, weight in zip(classes, weights):
        damped_weight = 1.0 + (weight - 1.0) * DAMPENING_FACTOR
        weight_dict[cls] = float(damped_weight)

    THRESHOLD = 10.0
    should_use_weights = imbalance_ratio >= THRESHOLD

    if imbalance_ratio >= THRESHOLD:
        decision_reason = f"Severe imbalance {imbalance_ratio:.2f}:1 ≥ {THRESHOLD}:1 → use class weights"
    elif imbalance_ratio > 3.0:
        decision_reason = f"Moderate imbalance {imbalance_ratio:.2f}:1 (3-10:1) → use threshold tuning, not weights"
    else:
        decision_reason = f"Mild imbalance {imbalance_ratio:.2f}:1 ≤ 3:1 → no intervention needed"

    print(f"\n{'='*70}")
    print("📊 CLASS DISTRIBUTION AND WEIGHTS ANALYSIS")
    print(f"{'='*70}")

    raw_weights = {cls: float(w) for cls, w in zip(classes, weights)}
    for cls in sorted(classes):
        count = label_counts[cls]
        raw_w = raw_weights[cls]
        damped_w = weight_dict[cls]
        percentage = (count / len(train_df)) * 100
        print(f"  {cls:20s}: {count:5d} samples ({percentage:5.1f}%) → raw: {raw_w:.3f}, damped: {damped_w:.3f}")

    print(f"{'-'*70}")
    print(f"  Imbalance Ratio    : {imbalance_ratio:.2f}:1")
    print(f"  Decision Threshold : {THRESHOLD:.1f}:1")
    print(f"  Dampening Factor   : {DAMPENING_FACTOR:.1f} (reduces extreme weights by 50%)")
    print(f"  Recommendation     : {'✓ USE class weights' if should_use_weights else '✗ NO class weights needed'}")
    print(f"  Reason             : {decision_reason}")
    print(f"{'='*70}\n")

    return weight_dict, should_use_weights, imbalance_ratio, decision_reason


def compute_metrics(eval_pred):
    """
    Called by Trainer after each eval step.
    Returns ROC AUC computed from the 2-class logits.
    """
    logits, labels = eval_pred
    # logits shape: [n_samples, 2]
    probs = torch.nn.functional.softmax(torch.tensor(logits, dtype=torch.float32), dim=1)
    prob_contradiction = probs[:, 1].numpy()  # P(class 1 = contradiction)

    if len(set(labels)) == 2:
        roc_auc = roc_auc_score(labels, prob_contradiction)
    else:
        roc_auc = 0.0  # Can't compute AUC with only one class in eval batch

    return {"roc_auc": roc_auc}


class TrainerWithClassWeights(Trainer):
    """
    Standard Trainer subclass that applies class weights to the CE loss.
    Much simpler than SFTTrainerWithClassWeights because SeqCls outputs
    2-class logits directly — no token-hunting required.
    """
    def __init__(self, class_weights_tensor=None, **kwargs):
        super().__init__(**kwargs)
        self.class_weights_tensor = class_weights_tensor
        if class_weights_tensor is not None:
            print(f"TrainerWithClassWeights: weights = {class_weights_tensor.tolist()}")

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.logits  # [batch_size, 2]

        if labels is not None and self.class_weights_tensor is not None:
            weight = self.class_weights_tensor.to(logits.device)
            loss_fct = torch.nn.CrossEntropyLoss(weight=weight)
            loss = loss_fct(logits.view(-1, 2), labels.view(-1))
        else:
            # Fall back to model's internal loss (unweighted)
            loss = outputs.loss

        return (loss, outputs) if return_outputs else loss


def initialize_trainer(config, model, tokenizer, dataset, training_arguments, run_name,
                       overfit_check_dataset=None):
    bio_model = use_bio_profile(config)
    early_stopping = EarlyStoppingCallback(
        early_stopping_patience=2 if bio_model else 4
    )

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    use_class_weights_arg = config.get("use_class_weights", "auto")
    auto_should_use = config.get("auto_class_weights_decision", False)

    if use_class_weights_arg == "auto":
        use_class_weights = auto_should_use
        decision_mode = "Automatic decision"
    elif use_class_weights_arg == "true":
        use_class_weights = True
        decision_mode = "Manual override (forced ON)"
    else:
        use_class_weights = False
        decision_mode = "Manual override (forced OFF)"

    imbalance_ratio = config.get("imbalance_ratio", None)
    decision_reason = config.get("class_weights_decision_reason", "Unknown")

    config["class_weights_enabled"] = use_class_weights
    config["class_weights_decision_mode"] = decision_mode

    print(f"\n{'='*70}")
    print("⚙️  FINAL CLASS WEIGHTS DECISION")
    print(f"{'='*70}")
    print(f"  Mode               : {decision_mode}")
    print(f"  Status             : {'✓ ENABLED' if use_class_weights else '✗ DISABLED'}")
    print(f"  Reason             : {decision_reason}")
    print(f"{'='*70}\n")

    if wandb.run is not None:
        tags = list(wandb.run.tags) if wandb.run.tags else []
        if use_class_weights:
            tags.append("class_weights_enabled")
            if imbalance_ratio:
                tags.append(f"imbalance_{imbalance_ratio:.1f}to1")
        else:
            tags.append("class_weights_disabled")
            if imbalance_ratio:
                tags.append(f"imbalance_{imbalance_ratio:.1f}to1_balanced")
        wandb.run.tags = tags

    args = TrainingArguments(**training_arguments)

    # When --overfit_check is set, evaluate on both val and MedNLI test simultaneously
    # so both curves appear in wandb. Trainer accepts a dict for eval_dataset.
    if overfit_check_dataset is not None:
        eval_dataset_arg = {"val": dataset["validation"], "mednli_test": overfit_check_dataset}
        print("🔍 overfit_check enabled: evaluating on val + MedNLI test every eval step")
    else:
        eval_dataset_arg = dataset["validation"]

    if use_class_weights and config.get("class_weights"):
        print("🔧 Initializing: TrainerWithClassWeights\n")
        # Build weight tensor ordered by class index: [w_non-contradiction, w_contradiction]
        cw = config["class_weights"]
        weight_tensor = torch.tensor([
            cw.get("non-contradiction", 1.0),
            cw.get("contradiction", 1.0),
        ], dtype=torch.float32)
        trainer = TrainerWithClassWeights(
            class_weights_tensor=weight_tensor,
            model=model,
            args=args,
            train_dataset=dataset["train"],
            eval_dataset=eval_dataset_arg,
            tokenizer=tokenizer,
            data_collator=collator,
            compute_metrics=compute_metrics,
            callbacks=[early_stopping],
        )
    else:
        print("🔧 Initializing: Standard Trainer\n")
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=dataset["train"],
            eval_dataset=eval_dataset_arg,
            tokenizer=tokenizer,
            data_collator=collator,
            compute_metrics=compute_metrics,
            callbacks=[early_stopping],
        )

    config["trainable_parameters"] = get_trainable_params(trainer.model)
    if hasattr(trainer.model, "print_trainable_parameters"):
        trainer.model.print_trainable_parameters()
    elif hasattr(trainer.model, "backbone") and hasattr(trainer.model.backbone, "print_trainable_parameters"):
        trainer.model.backbone.print_trainable_parameters()

    return trainer


def get_y_true(dataset_split):
    """
    Extract ground-truth labels from the dataset split as "yes"/"no" strings.
    The 'label' column contains "contradiction" / "non-contradiction".
    """
    return [
        "yes" if item["label"] == "contradiction" else "no"
        for item in dataset_split
    ]


def run_inference_seqcls(config, trainer, tokenizer, dataset, batch_size=8, threshold=0.5, split="test"):
    """
    SeqCls inference: feed tokenized sentence pairs, read logits[:, 1] as P(contradiction).
    No Yes/No token lookup — the 2-class head produces direct class probabilities.
    """
    trainer.model.eval()
    device = next(p.device for p in trainer.model.parameters() if not p.is_meta)
    predicted_classes = []
    predicted_probabilities = []

    split_data = list(dataset[split])
    num_samples = len(split_data)

    for i in tqdm(range(0, num_samples, batch_size), desc=f"SeqCls inference ({split})"):
        batch = split_data[i: i + batch_size]

        batch_texts = [
            f"Sentence 1: {item.get('sentence1', '')}\nSentence 2: {item.get('sentence2', '')}"
            for item in batch
        ]

        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)

        try:
            with torch.no_grad():
                outputs = trainer.model(**inputs)
                logits = outputs.logits  # [batch_size, 2]
                probs = torch.nn.functional.softmax(logits, dim=1)
                prob_contradiction = probs[:, 1].cpu().numpy()  # P(class 1 = contradiction)

                for score in prob_contradiction:
                    predicted_probabilities.append(float(score))
                    predicted_classes.append("yes" if score > threshold else "no")

        except Exception as e:
            logging.error(f"Error during batch inference: {str(e)}")
            predicted_classes.extend(["no"] * len(batch))
            predicted_probabilities.extend([0.0] * len(batch))

        if i % (batch_size * 10) == 0:
            torch.cuda.empty_cache()

    return predicted_classes[:num_samples], predicted_probabilities[:num_samples], split_data[:num_samples]


def evaluate_predictions(y_true, predicted_classes, predicted_probabilities):
    """
    Compute and log evaluation metrics.
    y_true: list of "yes"/"no" strings (ground truth).
    """
    unique_labels = list(set(y_true + predicted_classes))
    label_map = {label: i for i, label in enumerate(unique_labels)}
    y_true_numeric = [label_map[label] for label in y_true]

    accuracy = accuracy_score(y_true, predicted_classes)
    f1 = f1_score(y_true, predicted_classes, average="weighted", zero_division=0)
    f2 = fbeta_score(y_true, predicted_classes, beta=2, average="weighted", zero_division=0)
    recall = recall_score(y_true, predicted_classes, average="weighted", zero_division=0)
    precision = precision_score(y_true, predicted_classes, average="weighted", zero_division=0)

    roc_auc = None
    if predicted_probabilities is not None and len(set(y_true_numeric)) == 2:
        if 'yes' in label_map and 'no' in label_map:
            y_true_binary = [1 if label == 'yes' else 0 for label in y_true]
            roc_auc = roc_auc_score(y_true_binary, predicted_probabilities)
        else:
            print("\nWarning: Expected 'yes'/'no' labels but got:", unique_labels)
    elif predicted_probabilities is None:
        print("\nWarning: No probability scores available. ROC AUC cannot be computed.")
    else:
        print(f"\nWarning: ROC AUC requires binary classification (got {len(set(y_true_numeric))} classes)")

    print("\n" + "="*70)
    if roc_auc is not None:
        print(f"  ★  ROC AUC : {roc_auc:.4f}  (primary metric, threshold-independent)")
    else:
        print("  ★  ROC AUC : N/A  (probabilities not available)")
    print("="*70 + "\n")

    print(classification_report(y_true, predicted_classes))

    # Per-class (yes/no) metrics — needed for statistical significance comparison
    yes_f1        = f1_score(y_true, predicted_classes, pos_label="yes", average="binary", zero_division=0)
    yes_precision = precision_score(y_true, predicted_classes, pos_label="yes", average="binary", zero_division=0)
    yes_recall    = recall_score(y_true, predicted_classes, pos_label="yes", average="binary", zero_division=0)
    no_f1         = f1_score(y_true, predicted_classes, pos_label="no", average="binary", zero_division=0)
    no_precision  = precision_score(y_true, predicted_classes, pos_label="no", average="binary", zero_division=0)
    no_recall     = recall_score(y_true, predicted_classes, pos_label="no", average="binary", zero_division=0)

    wandb.log(
        {
            "roc_auc":       roc_auc if roc_auc is not None else 0.0,
            "accuracy":      accuracy,
            "f1_score":      f1,
            "f2_score":      f2,
            "recall":        recall,
            "precision":     precision,
            # Per-class breakdown (mirrors zero_shot.py for cross-run comparison)
            "yes/f1":        yes_f1,
            "yes/precision": yes_precision,
            "yes/recall":    yes_recall,
            "no/f1":         no_f1,
            "no/precision":  no_precision,
            "no/recall":     no_recall,
        }
    )

    ConfusionMatrixDisplay.from_predictions(y_true, predicted_classes, xticks_rotation=20)


def save_predictions_to_tsv(test_data, predicted_classes, predicted_probabilities, config):
    """
    Save predictions to TSV. Ground truth is read from the 'label' column directly
    (no text parsing needed in the SeqCls variant).
    """
    os.makedirs("prediction_results", exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = config["base_model_name"].replace("/", "_")
    test_basename = os.path.basename(config['test_data']).replace('.tsv', '')
    zero_shot_info = "_zeroshot" if config["zero_shot"] else "_finetuned_seqcls"
    method_data_basename = os.path.splitext(os.path.basename(config["method_data"]))[0]
    output_filename = (
        f"prediction_results/{model_name}_test_{test_basename}"
        f"_train_{method_data_basename}{zero_shot_info}_{timestamp}.tsv"
    )

    print(f"Saving predictions to {output_filename}")

    with open(output_filename, "w", encoding="utf-8") as f:
        if predicted_probabilities is not None:
            f.write("sentence1\tsentence2\tpredicted_label\tprob_contradiction\tgt_label\n")
        else:
            f.write("sentence1\tsentence2\tpredicted_label\tgt_label\n")

        for idx, (item, pred_label) in enumerate(zip(test_data, predicted_classes)):
            # Ground truth directly from the label column — no text parsing
            gt_label = "yes" if item.get("label", "") == "contradiction" else "no"

            sentence1 = str(item.get("sentence1", "")).replace("\t", " ").replace("\n", " ")
            sentence2 = str(item.get("sentence2", "")).replace("\t", " ").replace("\n", " ")

            if predicted_probabilities is not None:
                prob = predicted_probabilities[idx]
                f.write(f"{sentence1}\t{sentence2}\t{pred_label}\t{prob:.6f}\t{gt_label}\n")
            else:
                f.write(f"{sentence1}\t{sentence2}\t{pred_label}\t{gt_label}\n")

    print(f"Saved {len(predicted_classes)} prediction results to {output_filename}")
    if predicted_probabilities is not None:
        print(f"  ✓ Probability scores included for ROC AUC calculation")

    wandb.log({"predictions_file": output_filename})
    return output_filename


def calibrate_threshold_on_val(config, trainer, tokenizer, dataset):
    """
    Find the optimal classification threshold on the validation set by maximizing
    contradiction-class (yes) F1.
    """
    print("\n" + "="*70)
    print("THRESHOLD CALIBRATION ON VALIDATION SET")
    print("="*70)

    y_true_val = get_y_true(dataset["validation"])

    _, val_probs, _ = run_inference_seqcls(
        config, trainer, tokenizer, dataset, split="validation", threshold=0.5
    )

    if not val_probs or len(set(val_probs)) <= 1:
        print("  Warning: All probabilities identical. Using default threshold 0.5")
        print("="*70 + "\n")
        return 0.5

    thresholds = [round(t, 2) for t in np.arange(0.05, 1.0, 0.05)]
    best_threshold = 0.5
    best_f1 = -1.0

    print(f"  {'Threshold':>10}  {'Yes-F1':>8}  {'Yes-Recall':>10}  {'Yes-Prec':>9}")
    print(f"  {'-'*44}")
    for t in thresholds:
        preds = ["yes" if p > t else "no" for p in val_probs]
        if len(set(preds)) < 2:
            continue
        yes_f1     = f1_score(y_true_val, preds, pos_label="yes", average="binary", zero_division=0)
        yes_recall = recall_score(y_true_val, preds, pos_label="yes", average="binary", zero_division=0)
        yes_prec   = precision_score(y_true_val, preds, pos_label="yes", average="binary", zero_division=0)
        marker = "  ← best" if yes_f1 > best_f1 else ""
        print(f"  {t:>10.2f}  {yes_f1:>8.4f}  {yes_recall:>10.4f}  {yes_prec:>9.4f}{marker}")
        if yes_f1 > best_f1:
            best_f1 = yes_f1
            best_threshold = t

    print(f"\n  Best threshold : {best_threshold:.2f}  (yes-F1={best_f1:.4f} on val set)")
    print("="*70 + "\n")
    wandb.log({"calibrated_threshold": best_threshold, "val_yes_f1_at_threshold": best_f1})
    return best_threshold


def evaluate_on_dataset(config, trainer, tokenizer, test_dataset, data_dir):
    """
    Evaluate the (already trained) model on a single benchmark.

    method         -> test split, fixed threshold 0.5, so no in-domain data is used
    method + --pool_splits -> train, dev and test splits together, fixed threshold 0.5
    field/all      -> test split, threshold calibrated on dev
    Assumes a wandb run is already open; does NOT call wandb.finish().
    """
    def load_split(split):
        path = os.path.join(data_dir, f"{test_dataset}_{split}.tsv")
        return filter_valid_labels(pd.read_csv(path, sep="\t", on_bad_lines="skip"))

    test_path = os.path.join(data_dir, f"{test_dataset}_test.tsv")

    print(f"\n{'='*70}")
    print(f"EVALUATING ON: {test_dataset}")
    print(f"{'='*70}")

    test_df = load_split("test")
    calib_pool_size = config.get("calib_pool_size", 1000)
    if config.get("method"):
        splits = ["train", "dev", "test"] if config.get("pool_splits") else ["test"]
        eval_df = pd.concat(
            [test_df if split == "test" else load_split(split) for split in splits], ignore_index=True
        )
        print(f"  eval pool : {'+'.join(splits)} ({len(eval_df)} samples)")
        wandb.log({"eval_pool_source": "+".join(splits), "eval_n_samples": len(eval_df)})
        eval_dataset = DatasetDict({"test": Dataset.from_pandas(eval_df)})
        best_threshold = 0.5
    else:
        calib_df = load_split("dev")
        if len(calib_df) > calib_pool_size:
            calib_df, _ = train_test_split(
                calib_df,
                train_size=calib_pool_size,
                stratify=calib_df["label"],
                random_state=config.get("random_seed", 42),
            )
        calib_df = calib_df.reset_index(drop=True)
        print(f"  calib source : dev  ({len(calib_df)} samples, cap={calib_pool_size})")
        print(f"  test size    : {len(test_df)} samples")
        wandb.log({
            "calib_source": "dev",
            "calib_n_samples": len(calib_df),
            "test_n_samples": len(test_df),
        })
        eval_dataset = DatasetDict({
            "validation": Dataset.from_pandas(calib_df),
            "test": Dataset.from_pandas(test_df.reset_index(drop=True)),
        })
        # Calibrate threshold on dev (field/all mode — dev was not used for training)
        best_threshold = calibrate_threshold_on_val(config, trainer, tokenizer, eval_dataset)

    predicted_classes, predicted_probabilities, test_data = run_inference_seqcls(
        config, trainer, tokenizer, eval_dataset, threshold=best_threshold
    )

    # Temporarily patch test_data path in config for save_predictions_to_tsv filename
    original_test_data = config.get("test_data")
    config["test_data"] = test_path
    save_predictions_to_tsv(test_data, predicted_classes, predicted_probabilities, config)
    config["test_data"] = original_test_data

    y_true = get_y_true(eval_dataset["test"])
    evaluate_predictions(y_true, predicted_classes, predicted_probabilities)


def evaluate_model(config, trainer, tokenizer, dataset):
    if not config.get("zero_shot", False):
        best_threshold = calibrate_threshold_on_val(config, trainer, tokenizer, dataset)
    else:
        best_threshold = 0.5
        print("Zero-shot mode: skipping threshold calibration, using default 0.5")

    predicted_classes, predicted_probabilities, test_data = run_inference_seqcls(
        config, trainer, tokenizer, dataset, threshold=best_threshold
    )

    save_predictions_to_tsv(test_data, predicted_classes, predicted_probabilities, config)

    y_true = get_y_true(dataset["test"])
    evaluate_predictions(y_true, predicted_classes, predicted_probabilities)
    wandb.finish()


def _wandb_base_tags(config):
    tags = ["seqcls"]
    if config.get("test_all"):
        tags.append("train_once_test_all")
    for run_type in ["zero_shot", "method", "field", "all", "low_field_data"]:
        if config.get(run_type):
            tags.append(run_type)
    if config.get("method") or config.get("all"):
        method_data_basename = os.path.splitext(os.path.basename(config["method_data"]))[0]
        tags.append(method_data_basename)
    if config.get("method"):
        tags.append("eval_all_splits" if config.get("pool_splits") else "eval_test_split")
    else:
        tags.append("calib_dev_only")
    return tags


def _wandb_group_name(config):
    model_basename = config.get("base_model_name", "model")
    method_data_basename = os.path.splitext(os.path.basename(config["method_data"]))[0]
    return f"{model_basename} | train={method_data_basename}"[:128]


def setup_training_wandb(config):
    """Open the training wandb run (train/val curves). Call wandb.finish() after trainer.train()."""
    group_name = _wandb_group_name(config)
    model_basename = config.get("base_model_name", "model")
    method_data_basename = os.path.splitext(os.path.basename(config["method_data"]))[0]
    run_name = f"{model_basename} | train={method_data_basename}"
    tags = _wandb_base_tags(config) + ["training"]

    wandb.init(
        project="ffm",
        name=run_name,
        group=group_name,
        config=config,
        tags=tags,
    )
    if config.get("class_weights"):
        wandb.log({"class_weights": config["class_weights"]})
    return run_name


def setup_eval_wandb(config, test_dataset):
    """Open a fresh wandb run for a single test-dataset evaluation."""
    group_name = _wandb_group_name(config)
    model_basename = config.get("base_model_name", "model")
    method_data_basename = os.path.splitext(os.path.basename(config["method_data"]))[0]
    run_name = f"{model_basename} | train={method_data_basename} | test={test_dataset}"
    tags = _wandb_base_tags(config) + ["evaluation", test_dataset]

    wandb.init(
        project="ffm",
        name=run_name,
        group=group_name,
        config={**config, "eval_test_dataset": test_dataset, "test_data": test_dataset},
        tags=tags,
    )
    return run_name


def setup_wandb(config, untrained=False):
    """Legacy single-run setup — used when --test_all is NOT set (backward compat)."""
    method = f"_{config['method_data']}" if config["method"] or config["all"] else ""
    train_data = (
        f"_{config['field_train_data']}" if config["field"] or config["all"] else ""
    )
    finetune_data = "" if untrained else f"_finetune{method}{train_data}_"
    test_data = f"_test_{config['test_data']}_"
    wandb_project_name = "ffm"
    wandb_run_name = (
        f"{config['base_model_name']}{finetune_data}{test_data}"
        + datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    method_data_basename = os.path.splitext(os.path.basename(config["method_data"]))[0]
    group_name = f"SeqCls tuned on {method_data_basename}"[:128]

    tags = _wandb_base_tags(config)

    wandb.init(
        project=wandb_project_name,
        name=wandb_run_name,
        group=group_name,
        config=config,
        tags=tags,
    )

    if config.get("class_weights"):
        wandb.log({"class_weights": config["class_weights"]})

    return wandb_run_name


def find_lora_target_modules(model, config):
    allow = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "c_attn", "c_proj"}
    found = set()

    for name, module in model.named_modules():
        base = name.split(".")[-1]
        if base in allow:
            found.add(base)

    target_modules = sorted(found)
    print("Detected target modules for LoRA:", target_modules)
    config["lora_target_modules"] = target_modules
    return target_modules


def save_best_checkpoint(config, best_checkpoint_path):
    """
    Save the best checkpoint to best_models/ with config and metadata.
    Only saves LoRA adapter weights + config (no base model).
    """
    import json
    
    if not os.path.exists(best_checkpoint_path):
        print(f"⚠️  Best checkpoint not found: {best_checkpoint_path}")
        return
    
    run_id = config.get("run_id", "unknown")
    best_models_dir = "best_models"
    os.makedirs(best_models_dir, exist_ok=True)
    
    save_dir = os.path.join(best_models_dir, run_id)
    os.makedirs(save_dir, exist_ok=True)
    
    # Copy adapter files
    adapter_model_file = os.path.join(best_checkpoint_path, "adapter_model.safetensors")
    adapter_config_file = os.path.join(best_checkpoint_path, "adapter_config.json")
    
    if os.path.exists(adapter_model_file):
        shutil.copy(adapter_model_file, os.path.join(save_dir, "adapter_model.safetensors"))
        print(f"✓ Saved adapter weights to {save_dir}")
    
    if os.path.exists(adapter_config_file):
        shutil.copy(adapter_config_file, os.path.join(save_dir, "adapter_config.json"))
        print(f"✓ Saved adapter config to {save_dir}")
    
    # Save training config (all hyperparameters)
    training_config = {
        "run_id": run_id,
        "base_model_name": config.get("base_model_name"),
        "model_api_path": config.get("model_api_path"),
        "method_data": config.get("method_data"),
        "field_dataset": config.get("field_dataset"),
        "field_train_data": config.get("field_train_data"),
        "field_dev_data": config.get("field_dev_data"),
        "train_size": config.get("train_size"),
        "val_size": config.get("val_size"),
        "test_size": config.get("test_size"),
        "train_batch_size": config.get("train_batch_size"),
        "eval_batch_size": config.get("eval_batch_size"),
        "num_epochs": config.get("num_epochs"),
        "learning_rate": config.get("learning_rate"),
        "warmup_ratio": config.get("warmup_ratio"),
        "weight_decay": config.get("weight_decay"),
        "random_seed": config.get("random_seed"),
        "lora_r": config.get("lora_r"),
        "lora_alpha": config.get("lora_alpha"),
        "lora_dropout": config.get("lora_dropout"),
        "lora_target_modules": config.get("lora_target_modules"),
        "class_weights_enabled": config.get("class_weights_enabled"),
        "imbalance_ratio": config.get("imbalance_ratio"),
        "best_metric": config.get("best_metric"),
        "best_global_step": config.get("best_global_step"),
    }
    
    config_file = os.path.join(save_dir, "training_config.json")
    with open(config_file, "w") as f:
        json.dump(training_config, f, indent=2)
    print(f"✓ Saved training config to {config_file}")
    
    # Save human-readable metadata
    metadata_file = os.path.join(save_dir, "metadata.txt")
    with open(metadata_file, "w") as f:
        f.write(f"LoRA Adapter Checkpoint\n")
        f.write(f"{'='*60}\n\n")
        f.write(f"Run ID:              {run_id}\n")
        f.write(f"Base Model:          {config.get('base_model_name')}\n")
        f.write(f"Training Data:       {config.get('method_data').split('/')[-1]}\n")
        f.write(f"Training Mode:       {'method' if config.get('method') else 'field' if config.get('field') else 'all'}\n\n")
        f.write(f"Dataset Sizes:\n")
        f.write(f"  Train:             {config.get('train_size')} samples\n")
        f.write(f"  Val:               {config.get('val_size')} samples\n")
        f.write(f"  Test:              {config.get('test_size')} samples\n\n")
        f.write(f"Training Config:\n")
        f.write(f"  Epochs:            {config.get('num_epochs')}\n")
        f.write(f"  Batch Size:        {config.get('train_batch_size')}\n")
        f.write(f"  Learning Rate:     {config.get('learning_rate')}\n")
        f.write(f"  Warmup Ratio:      {config.get('warmup_ratio')}\n\n")
        f.write(f"LoRA Config:\n")
        f.write(f"  Rank:              {config.get('lora_r')}\n")
        f.write(f"  Alpha:             {config.get('lora_alpha')}\n")
        f.write(f"  Dropout:           {config.get('lora_dropout')}\n")
        f.write(f"  Target Modules:    {config.get('lora_target_modules')}\n\n")
        f.write(f"Performance:\n")
        f.write(f"  Best Metric:       {config.get('best_metric')}\n")
        f.write(f"  Best Global Step:  {config.get('best_global_step')}\n")
        f.write(f"  Class Imbalance:   {config.get('imbalance_ratio')}\n\n")
        f.write(f"Usage:\n")
        f.write(f"  python load_and_infer.py --adapter_path best_models/{run_id}\n")
    
    print(f"✓ Saved metadata to {metadata_file}\n")
    print(f"{'='*60}")
    print(f"✓ CHECKPOINT SAVED TO: {save_dir}/")
    print(f"  To retest on datasets:")
    print(f"  python load_and_infer.py --adapter_path best_models/{run_id} --test_all")
    print(f"{'='*60}\n")


def clean_run(config):
    if (
        config["base"] == "unsloth/mistral-7b-instruct-v0.3-bnb-4bit"
        and config["all"]
        and config["field_dataset"] == "hard_cardio"
    ):
        print(f"Skipping folder removal for {config['base']} and {config['field_dataset']} test data.")
        return
    
    if config.get("keep_model", False):
        # Find best checkpoint from trainer_state.json
        run_dir = config.get("output_dir")
        best_checkpoint_path = None
        
        # Look for best checkpoint marker in trainer_state files
        checkpoint_dirs = sorted([d for d in os.listdir(run_dir) if d.startswith("checkpoint-")])
        
        for checkpoint_dir in reversed(checkpoint_dirs):  # newest first
            trainer_state_file = os.path.join(run_dir, checkpoint_dir, "trainer_state.json")
            if os.path.exists(trainer_state_file):
                with open(trainer_state_file) as f:
                    state = json.load(f)
                    if state.get("best_model_checkpoint"):
                        best_checkpoint_path = state["best_model_checkpoint"]
                        # Extract best_metric for config
                        config["best_metric"] = state.get("best_metric")
                        config["best_global_step"] = state.get("best_global_step")
                        break
        
        if best_checkpoint_path and os.path.exists(best_checkpoint_path):
            save_best_checkpoint(config, best_checkpoint_path)
        else:
            print(f"⚠️  No best checkpoint found. Keeping entire folder: '{run_dir}'")
        
        return
    
    # Default: delete the run folder
    run_name = config["output_dir"]
    if os.path.exists(run_name) and os.path.isdir(run_name):
        try:
            shutil.rmtree(run_name)
            print(f"Folder '{run_name}' removed successfully.")
        except Exception as e:
            print(f"Error removing folder '{run_name}': {e}")
    else:
        print(f"Folder '{run_name}' does not exist.")


def main(config):
    random_seed = config.get("random_seed", 42)
    set_all_seeds(random_seed)

    model_parameters = get_model_parameters(config)
    model, tokenizer = load_model(model_parameters)

    bio_model = use_bio_profile(config)

    if bio_model:
        print("\n" + "="*70)
        print("BIO PROFILE DETECTED — applying LoRA (backbone not frozen)")
        print("="*70 + "\n")

    # prepare_model_for_kbit_training is needed for standard BnB models but
    # must be skipped for Unsloth dynamic 4-bit models (already prepared internally).
    if "unsloth-bnb-4bit" not in model_parameters["model_name"]:
        from peft import prepare_model_for_kbit_training
        model.backbone = prepare_model_for_kbit_training(model.backbone)

    lora_parameters = get_lora_parameters(model, config)

    if config.get("load_adapter"):
        from peft import PeftModel
        adapter_path = config["load_adapter"]
        print(f"Loading saved LoRA adapter from: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)
        model.eval()
        print("Adapter loaded. Skipping training.")
    else:
        model = apply_lora(model, lora_parameters)

    dataset = prepare_dataset(config)

    # Tokenize after prepare_dataset so sentence1/sentence2/label are still available
    # for save_predictions_to_tsv and get_y_true (we keep the raw dataset for those).
    raw_dataset = dataset  # keep original for inference-time label/text access
    tokenized_dataset = tokenize_dataset(dataset, tokenizer, max_length=model_parameters["model_max_seq_length"])

    # --overfit_check: also evaluate on MedNLI test every eval step
    overfit_check_dataset = None
    if config.get("overfit_check"):
        mednli_test_path = os.path.join(config["data_dir"], "MedNLI_test.tsv")
        print(f"\n[overfit_check] Loading MedNLI test from: {mednli_test_path}")
        mednli_df = pd.read_csv(mednli_test_path, sep="\t", on_bad_lines="skip")
        mednli_df = filter_valid_labels(mednli_df)
        mednli_raw = Dataset.from_pandas(mednli_df)
        overfit_check_dataset = tokenize_dataset(
            DatasetDict({"test": mednli_raw}), tokenizer,
            max_length=model_parameters["model_max_seq_length"]
        )["test"]
        print(f"[overfit_check] MedNLI test size: {len(overfit_check_dataset)} samples")

    training_arguments = get_training_arguments(config)

    if config.get("test_all"):
        # --- NEW MULTI-EVAL FLOW ---
        # 1. Training run
        setup_training_wandb(config)
        trainer = initialize_trainer(
            config, model, tokenizer, tokenized_dataset, training_arguments,
            run_name=f"{config.get('base_model_name','model')} | train={os.path.splitext(os.path.basename(config['method_data']))[0]}",
            overfit_check_dataset=overfit_check_dataset,
        )
        if not config["zero_shot"] and not config.get("load_adapter"):
            trainer.train()
        wandb.finish()  # close training run before eval loop

        # 2. Eval loop — one wandb run per test dataset
        data_dir = config["data_dir"]
        for test_dataset in ALL_TEST_DATASETS:
            setup_eval_wandb(config, test_dataset)
            evaluate_on_dataset(config, trainer, tokenizer, test_dataset, data_dir)
            wandb.finish()

        clean_run(config)  # delete checkpoint only after ALL evals complete

    else:
        # --- ORIGINAL SINGLE-DATASET FLOW (backward compatible) ---
        run_name = setup_wandb(config, untrained=config["zero_shot"] or bool(config.get("load_adapter")))
        trainer = initialize_trainer(
            config, model, tokenizer, tokenized_dataset, training_arguments, run_name,
            overfit_check_dataset=overfit_check_dataset,
        )
        if not config["zero_shot"] and not config.get("load_adapter"):
            trainer.train()
        evaluate_model(config, trainer, tokenizer, raw_dataset)
        clean_run(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--yaml",
        dest="yaml",
        type=str,
        help="The yaml file",
        default="qwen2.5-7B-Instruct-bnb-4bit.yaml",
    )
    parser.add_argument(
        "--method_data",
        dest="method_data",
        type=str,
        required=False,
        help="The method data file that will be used for finetuning",
        default="generated_result_conclusion_dataset.tsv",
    )
    parser.add_argument(
        "--field_dataset",
        dest="field_dataset",
        type=str,
        required=False,
        help="field datasets that will be used for finetuning validation and testing",
        default="hard_cardio",
    )
    parser.add_argument(
        "--data_dir",
        dest="data_dir",
        type=str,
        required=False,
        default="../data/field_data",
        help="Base directory for data files (default: ../data/field_data)",
    )
    parser.add_argument(
        "--eval_steps",
        dest="eval_steps",
        type=int,
        required=False,
        default=100,
        help="The number of eval steps",
    )
    parser.add_argument(
        "--train_batch_size",
        dest="train_batch_size",
        type=int,
        default=4,
        required=False,
    )
    parser.add_argument(
        "--eval_batch_size",
        dest="eval_batch_size",
        type=int,
        default=4,
        required=False,
    )
    parser.add_argument(
        "--num_epochs",
        dest="num_epochs",
        type=int,
        required=False,
        default=15,
        help="number of epochs",
    )
    parser.add_argument("--zero_shot", action="store_true")
    parser.add_argument("--method", action="store_true")
    parser.add_argument("--field", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--low_field_data", action="store_true")
    parser.add_argument("--test_on_train", action="store_true", help="Use training data as test data (for overfitting validation)")
    parser.add_argument("--keep_model", action="store_true", help="Keep the trained model checkpoint after inference (default: delete it)")
    parser.add_argument(
        "--load_adapter",
        dest="load_adapter",
        type=str,
        default=None,
        help="Path to a saved LoRA adapter checkpoint directory. Loads the adapter and skips training.",
    )
    parser.add_argument(
        "--use_class_weights",
        type=str,
        choices=["auto", "true", "false"],
        default="auto",
        help="Class weights: 'auto' (≤3:1 no weights, 3-10:1 threshold tuning, ≥10:1 use weights), 'true' (force enable), 'false' (force disable)",
    )
    parser.add_argument("--test_all", action="store_true",
        help="After training, evaluate on all datasets in ALL_TEST_DATASETS (one wandb run per dataset)")
    parser.add_argument("--pool_splits", action="store_true",
        help="With --method --test_all, evaluate on the train, dev and test splits together instead of the test split only")
    parser.add_argument("--training_profile", choices=["paper", "bio"], default="paper",
        help="'paper': the paper's fine-tuning table (default). 'bio': lr 5e-5, 3 epochs, LoRA r=4, alpha=8, dropout 0.20 on q_proj+v_proj")
    parser.add_argument("--overfit_check", action="store_true",
        help="Also evaluate on MedNLI test every eval step alongside val, so both curves appear in wandb for overfitting inspection")
    parser.add_argument(
        "--calib_pool_size",
        type=int,
        default=1000,
        help="Max samples used for threshold calibration. Used in field/all mode only.",
    )
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument(
        "--random_seed",
        dest="random_seed",
        type=int,
        required=False,
        default=42,
        help="Random seed for reproducibility",
    )

    args = vars(parser.parse_args())
    model_info = load_model_info(args["yaml"])
    args.update(model_info)

    if "train_batch_size" in model_info:
        args["train_batch_size"] = model_info["train_batch_size"]
    if "eval_batch_size" in model_info:
        args["eval_batch_size"] = model_info["eval_batch_size"]

    data_dir = args["data_dir"]

    if not os.path.isabs(args["method_data"]) and os.sep not in args["method_data"]:
        args["method_data"] = os.path.join(data_dir, args["method_data"])

    args["field_train_data"] = os.path.join(data_dir, f"{args['field_dataset']}_train.tsv")
    args["field_dev_data"] = os.path.join(data_dir, f"{args['field_dataset']}_dev.tsv")
    args["test_data"] = os.path.join(data_dir, f"{args['field_dataset']}_test.tsv")

    if args.get("test_on_train"):
        args["test_data"] = args["method_data"]
        print(f"Overriding test data - using training data for overfitting validation: {args['test_data']}")

    logging.debug(
        f"datasets for finetuning are {args['field_train_data']} {args['field_dev_data']} {args['test_data']} {args['method_data']}"
    )

    required_files = [args["test_data"]]
    if args["method"] or args["all"]:
        required_files.append(args["method_data"])
    if args["field"] or args["all"]:
        required_files += [args["field_train_data"], args["field_dev_data"]]
    if args["overfit_check"]:
        required_files.append(os.path.join(data_dir, "MedNLI_test.tsv"))
    if args["test_all"]:
        if not args["method"]:
            splits = ["dev", "test"]
        elif args["pool_splits"]:
            splits = ["train", "dev", "test"]
        else:
            splits = ["test"]
        required_files += benchmark_files(data_dir, splits)
    check_data_files(list(dict.fromkeys(required_files)))

    main(args)
