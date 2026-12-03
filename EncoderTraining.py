"""Train supported encoder models for DiCo-NLI classification."""
from collections import defaultdict, deque
from dataclasses import dataclass
import math
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, EarlyStoppingCallback, Trainer, TrainerCallback,
                          TrainingArguments)
from transformers.trainer_callback import PrinterCallback, ProgressCallback
from transformers.trainer_utils import enable_full_determinism, set_seed

from DataHandler import LABELS, LABEL_TO_ID


MODEL_IDS = {
    "deberta-v3-base": "microsoft/deberta-v3-base",
    "modernbert-base": "answerdotai/ModernBERT-base",
    "gte-en-mlm-base": "Alibaba-NLP/gte-en-mlm-base",
    "bert-base-uncased": "google-bert/bert-base-uncased",
}
REVERSE_LABEL_IDS = [
    LABEL_TO_ID[{"BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
                 "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT"}.get(label, label)]
    for label in LABELS
]
PAIR_BATCH_LAYOUTS = ("mixed", "grouped")


def validation_metrics(prediction):
    """Measure classification performance on the validation predictions."""
    logits = prediction.predictions
    labels = prediction.label_ids
    predicted = logits.argmax(axis=-1)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=range(len(LABELS)), zero_division=0,
    )
    metrics = {"f1": float(np.average(f1, weights=support)),
               "accuracy": accuracy_score(labels, predicted)}
    for index, label in enumerate(LABELS):
        metrics[f"{label}_precision"] = float(precision[index])
        metrics[f"{label}_recall"] = float(recall[index])
        metrics[f"{label}_f1"] = float(f1[index])
    return metrics


class TrainingProgress(ProgressCallback):
    """Keep progress bars without printing metrics saved in results.csv."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        pass


class PruningCallback(TrainerCallback):
    """Report validation weighted F1 to Optuna after each epoch."""

    def __init__(self, trial):
        self.trial = trial

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        self.trial.report(metrics["eval_f1"], step=round(state.epoch))
        if self.trial.should_prune():
            from optuna import TrialPruned

            raise TrialPruned()


@dataclass
class TrainingConfig:
    model: str
    epochs: float = 3
    batch_size: int = 16
    learning_rate: float = 2e-5
    max_length: int = 128
    gradient_accumulation_steps: int = 1
    weight_decay: float = 0.0
    seed: int = 42
    precision: str = "float32"
    patience: int = 3
    deterministic: bool = False
    train_limit: int | None = None  # Only used for quick tests; None means the full training set.
    warmup_ratio: float = 0.0  # Fraction of training steps used to ramp the learning rate up from 0.
    pair_batches: bool = False
    consistency_weight: float = 0.0
    pair_batch_layout: str = "mixed"


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, pairs, labels, tokenizer, max_length, pair_groups=None):
        if labels is None or len(pairs) == 0 or len(pairs) != len(labels):
            raise ValueError("Training requires nonempty text pairs and one label per pair")
        if any(not isinstance(label, (int, np.integer)) or not 0 <= label < len(LABELS) for label in labels):
            raise ValueError("Training labels must be integer IDs from DataHandler")
        self.pairs, self.labels, self.tokenizer, self.max_length = pairs, labels, tokenizer, max_length
        self.pair_groups = pair_groups

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        first, second = self.pairs[index]
        tokens = self.tokenizer(str(first), str(second), truncation=True, max_length=self.max_length)
        tokens["labels"] = int(self.labels[index])
        if self.pair_groups is not None:
            tokens["pair_group"] = self.pair_groups[index]
        return tokens


def find_reverse_pairs(pairs, pair_ids):
    """Match disjoint reversals within each source pair."""
    pending = defaultdict(deque)
    matched, pair_groups = [], [-1] * len(pairs)
    for index, (pair_id, (first, second)) in enumerate(zip(pair_ids, pairs)):
        candidates = pending[pair_id, second, first]
        if candidates:
            partner = candidates.popleft()
            pair_groups[partner] = pair_groups[index] = len(matched)
            matched.append([partner, index])
        else:
            pending[pair_id, first, second].append(index)
    singles = [index for index, group in enumerate(pair_groups) if group == -1]
    return matched, singles, pair_groups


class ReversePairBatchSampler:
    """Shuffle complete pairs and single examples while keeping partners together."""

    def __init__(self, pairs, singles, batch_size, seed, layout="mixed"):
        self.pairs, self.singles = pairs, singles
        self.batch_size, self.seed = batch_size, seed
        self.layout = layout
        self.drop_last = False
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        pairs = [self.pairs[index] for index in rng.permutation(len(self.pairs))]
        singles = [self.singles[index] for index in rng.permutation(len(self.singles))]
        batches = self.mixed_batches(pairs, singles) if self.layout == "mixed" else self.grouped_batches(pairs, singles)
        for index in rng.permutation(len(batches)):
            yield batches[index]

    def mixed_batches(self, pairs, singles):
        batches = [[] for _ in range(len(self))]
        for index, pair in enumerate(pairs):
            batches[index % len(batches)].extend(pair)
        # Spread single rows across batches before adding a second row to any batch.
        available = (batch for _ in range(self.batch_size) for batch in batches if len(batch) < self.batch_size)
        for row, batch in zip(singles, available):
            batch.append(row)
        return batches

    def grouped_batches(self, pairs, singles):
        pairs_per_batch = self.batch_size // 2
        batches = []
        for start in range(0, len(pairs), pairs_per_batch):
            batch = [index for pair in pairs[start:start + pairs_per_batch] for index in pair]
            vacancies = self.batch_size - len(batch)
            batch.extend(singles[:vacancies])
            del singles[:vacancies]
            batches.append(batch)
        batches.extend(singles[start:start + self.batch_size] for start in range(0, len(singles), self.batch_size))
        return batches

    def __len__(self):
        pair_batches = math.ceil(len(self.pairs) / (self.batch_size // 2))
        if self.layout == "mixed":
            examples = 2 * len(self.pairs) + len(self.singles)
            return max(pair_batches, math.ceil(examples / self.batch_size))
        vacancies = pair_batches * self.batch_size - 2 * len(self.pairs)
        return pair_batches + math.ceil(max(0, len(self.singles) - vacancies) / self.batch_size)


class ConsistencyTrainer(Trainer):
    def __init__(self, *, batch_sampler, consistency_weight, **kwargs):
        super().__init__(**kwargs)
        self.batch_sampler = batch_sampler
        self.consistency_weight = consistency_weight
        self.model_accepts_loss_kwargs = False

    def get_train_dataloader(self):
        return self.accelerator.prepare(torch.utils.data.DataLoader(
            self.train_dataset, batch_sampler=self.batch_sampler, collate_fn=self.collate_pairs,
            pin_memory=self.args.dataloader_pin_memory,
        ))

    def collate_pairs(self, examples):
        positions = {}
        pair_positions = []
        for index, example in enumerate(examples):
            group = example.pop("pair_group")
            if group >= 0:
                if group in positions:
                    pair_positions.append((positions.pop(group), index))
                else:
                    positions[group] = index
        batch = self.data_collator(examples)
        batch["pair_positions"] = torch.tensor(pair_positions, dtype=torch.long).reshape(-1, 2)
        return batch

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        positions = inputs.pop("pair_positions", None)
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True)
        if positions is not None and positions.numel() and self.consistency_weight:
            log_probs = outputs.logits.float().log_softmax(dim=-1)
            first = log_probs[positions[:, 0]]
            reversed_second = log_probs[positions[:, 1]][:, REVERSE_LABEL_IDS]
            midpoint = torch.logaddexp(first, reversed_second) - math.log(2)
            divergence = (first.exp() * (first - midpoint)
                          + reversed_second.exp() * (reversed_second - midpoint)).sum(dim=-1)
            loss = loss + self.consistency_weight * divergence.mean() / 2
        return (loss, outputs) if return_outputs else loss


def train_encoder(pairs, labels, val_pairs, val_labels, config: TrainingConfig, *, trial=None, pair_ids=None):
    """Return the best model, tokenizer, loss history and best epoch."""
    if config.model not in MODEL_IDS:
        raise ValueError(f"Unknown model {config.model!r}; choose from {', '.join(MODEL_IDS)}")
    if (config.epochs <= 0 or
        config.batch_size < 1 or
        config.max_length < 2 or
        config.gradient_accumulation_steps < 1 or
        config.learning_rate <= 0 or
        config.weight_decay < 0 or
        not 0 <= config.warmup_ratio < 1
    ):
        raise ValueError("Invalid training hyperparameters")
    if config.patience < 1:
        raise ValueError("patience must be a positive number of epochs")
    if config.precision not in {"float32", "float16", "bfloat16"}:
        raise ValueError("precision must be float32, float16, or bfloat16")
    if config.precision != "float32" and not torch.cuda.is_available():
        raise ValueError("Mixed precision requires CUDA")
    # Validate before loading large model weights.
    if labels is None or len(pairs) == 0 or len(pairs) != len(labels):
        raise ValueError("Training requires nonempty text pairs and one label per pair")
    if not math.isfinite(config.consistency_weight) or config.consistency_weight < 0:
        raise ValueError("consistency_weight must be finite and nonnegative")
    if config.consistency_weight and not config.pair_batches:
        raise ValueError("Consistency loss requires pair_batches")
    pair_groups = None
    if config.pair_batches:
        if config.pair_batch_layout not in PAIR_BATCH_LAYOUTS:
            raise ValueError(f"Unknown pair batch layout: {config.pair_batch_layout}")
        if config.batch_size < 2 or pair_ids is None or len(pair_ids) != len(pairs):
            raise ValueError("Pair-aware batching requires batch size >= 2 and a pair ID for every training row")
        reverse_pairs, singles, pair_groups = find_reverse_pairs(pairs, pair_ids)
        if not reverse_pairs and config.consistency_weight:
            raise ValueError("Consistency loss requires at least one reverse pair in the training data")
    if config.deterministic:
        enable_full_determinism(config.seed)
    else:
        set_seed(config.seed)
    model_id = MODEL_IDS[config.model]
    trust_remote_code = config.model == "gte-en-mlm-base"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL_TO_ID,
        problem_type="single_label_classification", trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    dataset = PairDataset(pairs, labels, tokenizer, config.max_length, pair_groups)
    val_dataset = PairDataset(val_pairs, val_labels, tokenizer, config.max_length)
    # Checkpoints are temporary; the best weights are loaded before cleanup.
    with TemporaryDirectory(prefix="dico_training_") as temporary_dir:
        arguments = TrainingArguments(
            output_dir=temporary_dir, num_train_epochs=config.epochs,
            per_device_train_batch_size=config.batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            learning_rate=config.learning_rate, weight_decay=config.weight_decay,
            warmup_ratio=config.warmup_ratio, seed=config.seed, data_seed=config.seed, full_determinism=config.deterministic,
            fp16=config.precision == "float16", bf16=config.precision == "bfloat16",
            save_strategy="epoch", save_total_limit=2, report_to="none", logging_strategy="epoch",
            eval_strategy="epoch", per_device_eval_batch_size=config.batch_size,
            load_best_model_at_end=True, metric_for_best_model="eval_f1", greater_is_better=True,
        )
        trainer_options = dict(model=model, args=arguments, train_dataset=dataset, eval_dataset=val_dataset,
                               data_collator=DataCollatorWithPadding(tokenizer), processing_class=tokenizer,
                               compute_metrics=validation_metrics)
        if config.pair_batches:
            batch_sampler = ReversePairBatchSampler(
                reverse_pairs, singles, config.batch_size, config.seed, config.pair_batch_layout,
            )
            trainer = ConsistencyTrainer(batch_sampler=batch_sampler, consistency_weight=config.consistency_weight,
                                         **trainer_options)
        else:
            trainer = Trainer(**trainer_options)
        trainer.remove_callback(ProgressCallback)
        trainer.remove_callback(PrinterCallback)
        trainer.add_callback(TrainingProgress())
        if trial is None:
            trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=config.patience))
        else:
            trainer.add_callback(PruningCallback(trial))
        trainer.train()
        train_logs = [entry for entry in trainer.state.log_history if "loss" in entry]
        eval_logs = [entry for entry in trainer.state.log_history if "eval_loss" in entry]
        if len(train_logs) != len(eval_logs) or not train_logs:
            raise RuntimeError("Could not match training and validation loss logs")
        if not trainer.state.best_model_checkpoint:
            raise RuntimeError("Training did not produce a best checkpoint")
        best_step = int(trainer.state.best_model_checkpoint.rsplit("-", 1)[-1])
        best_logs = [entry for entry in eval_logs if entry["step"] == best_step]
        if len(best_logs) != 1:
            raise RuntimeError("Could not identify the best checkpoint epoch")
        best_epoch = best_logs[0]["epoch"]
        loss_history = []
        for train_log, eval_log in zip(train_logs, eval_logs):
            if abs(train_log["epoch"] - eval_log["epoch"]) > 1e-6:
                raise RuntimeError("Training and validation losses have different epoch values")
            per_label = {
                label: {metric: eval_log[f"eval_{label}_{metric}"] for metric in ("precision", "recall", "f1")}
                for label in LABELS
            }
            loss_history.append({"epoch": train_log["epoch"], "train_loss": train_log["loss"],
                                 "val_loss": eval_log["eval_loss"], "val_f1": eval_log["eval_f1"],
                                 "val_per_label": per_label})
    return trainer.model, tokenizer, loss_history, best_epoch
