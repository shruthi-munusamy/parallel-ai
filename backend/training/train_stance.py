"""
Fine-tune DeBERTa-v3 for stance on FEVER + VitaminC.

FEVER supplies 185k Wikipedia claim/evidence pairs; VitaminC adds
counterfactual pairs ("aspirin reduces fever" vs "aspirin does not reduce
fever") that standard NLI models tend to miss.

Labels: REFUTES=0, NOT ENOUGH INFO=1, SUPPORTS=2.
"""

import logging
import os

import numpy as np
import torch
from datasets import load_dataset, concatenate_datasets, Dataset
from sklearn.metrics import f1_score, classification_report
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Configuration ────────────────────────────────────────────────────────────

MODEL_NAME   = "microsoft/deberta-v3-base"
OUTPUT_DIR   = "./checkpoints/stance_deberta"
MAX_LENGTH   = 512
BATCH_SIZE   = 16          # per-device; effective = 16 * grad_accum
GRAD_ACCUM   = 2           # effective batch size = 32
EPOCHS       = int(os.getenv("TRAIN_EPOCHS", 3))
LR           = 2e-5
WARMUP_RATIO = 0.06
WEIGHT_DECAY = 0.01
SEED         = 42

# Cap dataset size for a quick CPU smoke test; leave unset for a real run.
MAX_TRAIN_SAMPLES = os.getenv("MAX_TRAIN_SAMPLES")
MAX_VAL_SAMPLES = os.getenv("MAX_VAL_SAMPLES")

LABEL2ID = {"REFUTES": 0, "NOT ENOUGH INFO": 1, "SUPPORTS": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# ── Data loading ─────────────────────────────────────────────────────────────

def load_fever(splits=("train", "dev")):
    """
    FEVER via pietrolesci/nli_fever (Parquet, gold evidence joined), since the
    original "fever" loading script no longer runs on datasets >= 3.0. Its
    premise/hypothesis fields are the reverse of NLI convention, so they are
    swapped here. Its "test" split is unlabeled.

    Returns one Dataset per requested split, in order.
    """
    logger.info("Loading FEVER dataset...")
    dataset = load_dataset("pietrolesci/nli_fever")

    def process_fever(example):
        label_str = example["fever_gold_label"]
        if label_str not in LABEL2ID:
            return None
        return {
            "premise":    example["hypothesis"],
            "hypothesis": example["premise"],
            "label":      LABEL2ID[label_str],
        }

    def filter_and_map(split):
        processed = []
        for ex in dataset[split]:
            result = process_fever(ex)
            if result and result["premise"]:
                processed.append(result)
        return Dataset.from_list(processed)

    results = tuple(filter_and_map(split) for split in splits)
    logger.info("FEVER: %s", ", ".join(f"{s} {len(d)}" for s, d in zip(splits, results)))
    return results


def load_vitaminc(splits=("train", "validation")):
    """
    VitaminC, already in (evidence, claim, label) form. Returns one Dataset per
    requested split, in order. Its "test" split is labeled.
    """
    logger.info("Loading VitaminC dataset...")
    dataset = load_dataset("tals/vitaminc")

    def process_vitaminc(example):
        label_str = example["label"]
        if label_str not in LABEL2ID:
            return None
        return {
            "premise":    example["evidence"],
            "hypothesis": example["claim"],
            "label":      LABEL2ID[label_str]
        }

    def filter_and_map(split):
        processed = []
        for ex in dataset[split]:
            result = process_vitaminc(ex)
            if result and result["premise"]:
                processed.append(result)
        return Dataset.from_list(processed)

    results = tuple(filter_and_map(split) for split in splits)
    logger.info("VitaminC: %s", ", ".join(f"{s} {len(d)}" for s, d in zip(splits, results)))
    return results


# ── Tokenization ─────────────────────────────────────────────────────────────

def build_tokenize_fn(tokenizer):
    def tokenize(examples):
        return tokenizer(
            examples["premise"],
            examples["hypothesis"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,   # dynamic padding in DataCollator
        )
    return tokenize


# ── Metrics ──────────────────────────────────────────────────────────────────

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    macro_f1 = f1_score(labels, predictions, average="macro")
    per_class = f1_score(labels, predictions, average=None)

    return {
        "macro_f1":       macro_f1,
        "f1_refutes":     per_class[0],
        "f1_nei":         per_class[1],
        "f1_supports":    per_class[2],
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    torch.manual_seed(SEED)

    # A driver/CUDA-build mismatch silently falls back to CPU; make it visible.
    cuda_ok = torch.cuda.is_available()
    logger.info(
        "torch=%s cuda_build=%s cuda_available=%s",
        torch.__version__, torch.version.cuda, cuda_ok,
    )
    if cuda_ok:
        logger.info("GPU: %s", torch.cuda.get_device_name(0))
    else:
        logger.warning(
            "No CUDA GPU visible to torch -- training will run on CPU and is "
            "very unlikely to finish within the job's time limit."
        )

    fever_train, fever_val   = load_fever()
    vitaminc_train, vitaminc_val = load_vitaminc()

    train_dataset = concatenate_datasets([fever_train, vitaminc_train]).shuffle(seed=SEED)
    val_dataset   = concatenate_datasets([fever_val, vitaminc_val]).shuffle(seed=SEED)

    if MAX_TRAIN_SAMPLES:
        train_dataset = train_dataset.select(range(min(int(MAX_TRAIN_SAMPLES), len(train_dataset))))
    if MAX_VAL_SAMPLES:
        val_dataset = val_dataset.select(range(min(int(MAX_VAL_SAMPLES), len(val_dataset))))

    logger.info("Combined: train %d, val %d", len(train_dataset), len(val_dataset))

    # Explicit float32: the default "auto" dtype loads the stored fp16 weights,
    # which give NaN logits on CPU and MPS. Mixed precision is set via fp16= below.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        dtype=torch.float32,
        # The main revision only has pytorch_model.bin, which transformers
        # refuses to torch.load below torch 2.6 (CVE-2025-32434).
        use_safetensors=True,
    )

    tokenize_fn = build_tokenize_fn(tokenizer)
    train_dataset = train_dataset.map(tokenize_fn, batched=True, remove_columns=["premise", "hypothesis"])
    val_dataset   = val_dataset.map(tokenize_fn,   batched=True, remove_columns=["premise", "hypothesis"])

    # Newer transformers dropped warmup_ratio, so convert it to steps.
    steps_per_epoch = -(-len(train_dataset) // (BATCH_SIZE * GRAD_ACCUM))  # ceil div
    warmup_steps = int(WARMUP_RATIO * steps_per_epoch * EPOCHS)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=32,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        warmup_steps=warmup_steps,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="steps",
        eval_steps=int(os.getenv("EVAL_STEPS", 1000)),
        save_strategy="steps",
        save_steps=int(os.getenv("EVAL_STEPS", 1000)),
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        logging_steps=200,
        report_to="none",    # swap to "wandb" when W&B is configured
        seed=SEED,
        dataloader_num_workers=4,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    logger.info("Starting training...")
    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    logger.info("Model saved to %s", OUTPUT_DIR)

    predictions = trainer.predict(val_dataset)
    preds = np.argmax(predictions.predictions, axis=-1)
    labels = predictions.label_ids
    print("\n" + classification_report(labels, preds, target_names=["REFUTES", "NOT ENOUGH INFO", "SUPPORTS"]))


if __name__ == "__main__":
    main()
