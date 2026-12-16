"""Train supported encoder models for DiCo-NLI classification."""
from collections import defaultdict, deque
from dataclasses import dataclass
from functools import partial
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
from transformers.modeling_outputs import SequenceClassifierOutput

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
LOSS_FUNCTIONS = ("jsd", "kld")
CONSISTENCY_MODES = ("paired", "cumulative", "percentage")
PAIR_BATCH_LAYOUTS = ("mixed", "grouped", "stratified")


def pair_divergence(logits, positions, loss_function="jsd"):
    """Align the reversed labels and compare distributions in float32."""
    log_probs = logits.float().log_softmax(dim=-1)
    first = log_probs[positions[:, 0]]
    reversed_second = log_probs[positions[:, 1]][:, REVERSE_LABEL_IDS]
    if loss_function == "kld":
        # Equation (2): KL(original || aligned reverse), with gradients through both.
        return (first.exp() * (first - reversed_second)).sum(dim=-1)
    if loss_function != "jsd":
        raise ValueError(f"Unknown loss function: {loss_function}")
    midpoint = torch.logaddexp(first, reversed_second) - math.log(2)
    return (first.exp() * (first - midpoint)
            + reversed_second.exp() * (reversed_second - midpoint)).sum(dim=-1) / 2


def validation_metrics(prediction, pair_positions=(), decompose=False):
    """Measure classification performance on the validation predictions.

    `pair_positions` lists the reverse pairs in the validation data. Their mean JSD is
    reported for analysis; it is not part of the validation loss.
    """
    logits = prediction.predictions
    labels = prediction.label_ids
    predicted = decomposed_predictions(torch.as_tensor(logits)).numpy() if decompose else logits.argmax(axis=-1)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=range(len(LABELS)), zero_division=0,
    )
    metrics = {"f1": float(np.average(f1, weights=support)),
               "accuracy": accuracy_score(labels, predicted)}
    for index, label in enumerate(LABELS):
        metrics[f"{label}_precision"] = float(precision[index])
        metrics[f"{label}_recall"] = float(recall[index])
        metrics[f"{label}_f1"] = float(f1[index])
    if len(pair_positions):
        metrics["jsd"] = float(pair_divergence(torch.as_tensor(logits), torch.as_tensor(pair_positions)).mean())
    return metrics


class TrainingProgress(ProgressCallback):
    """Keep progress bars without printing metrics saved in results.csv."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        pass


class PruningCallback(TrainerCallback):
    """Report validation loss to Optuna after each epoch and keep the validation JSD."""

    def __init__(self, trial):
        self.trial = trial
        self.val_jsd = {}

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        if "eval_jsd" in metrics:
            self.val_jsd[round(state.epoch)] = metrics["eval_jsd"]
            self.trial.set_user_attr("val_jsd", dict(self.val_jsd))
        self.trial.report(metrics["eval_loss"], step=round(state.epoch))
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
    consistency_mode: str = "paired"
    consistency_schedule: str = "fixed"
    loss_function: str = "jsd"
    pair_batch_layout: str = "mixed"
    decompose: bool = False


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


# For an ordered pair (A, B), the first question asks whether A follows from B.
BINARY_TARGETS = ((1, 0), (1, 1), (0, 1), (0, 0))


def decomposed_log_probs(first_logits, second_logits):
    """Four-label log probabilities from the two directional binary classifiers."""
    first = first_logits.float().log_softmax(dim=-1)
    second = second_logits.float().log_softmax(dim=-1)
    return torch.stack([first[:, a] + second[:, b] for a, b in BINARY_TARGETS], dim=-1)


def decomposed_predictions(logits):
    """Apply the same no-on-tie decision to both binary questions."""
    probs = logits.exp()
    first_yes = (probs[:, 0] + probs[:, 1]) > (probs[:, 2] + probs[:, 3])
    second_yes = (probs[:, 1] + probs[:, 2]) > (probs[:, 0] + probs[:, 3])
    return torch.where(first_yes, torch.where(second_yes, 1, 0),
                       torch.where(second_yes, 2, 3))


class DecomposedDataset(PairDataset):
    def __getitem__(self, index):
        first, second = self.pairs[index]
        # The first input is premise B, hypothesis A: does A follow from B?
        forward = self.tokenizer(str(second), str(first), truncation=True, max_length=self.max_length)
        reverse = self.tokenizer(str(first), str(second), truncation=True, max_length=self.max_length)
        item = {"first": forward, "second": reverse, "labels": int(self.labels[index])}
        if self.pair_groups is not None:
            item["pair_group"] = self.pair_groups[index]
        return item


def batch_pair_positions(examples):
    """Recover (original, reverse) positions independently of the batch shuffle."""
    pending, matched = {}, []
    for index, example in enumerate(examples):
        group, is_reverse = example.pop("pair_group")
        if group < 0:
            continue
        if group in pending:
            partner = pending.pop(group)
            matched.append((partner, index) if is_reverse else (index, partner))
        else:
            pending[group] = index
    return torch.tensor(matched, dtype=torch.long).reshape(-1, 2)


class DecomposedCollator:
    def __init__(self, tokenizer):
        self.padding = DataCollatorWithPadding(tokenizer)

    def __call__(self, examples):
        first = self.padding([example["first"] for example in examples])
        second = self.padding([example["second"] for example in examples])
        batch = {f"first_{key}": value for key, value in first.items()}
        batch.update({f"second_{key}": value for key, value in second.items()})
        batch["labels"] = torch.tensor([example["labels"] for example in examples])
        if "pair_group" in examples[0]:
            batch["pair_positions"] = batch_pair_positions(examples)
        return batch


def find_reverse_pairs(pairs, pair_ids, instance_ids=None):
    """Match disjoint reversals within each source pair."""
    pending = defaultdict(deque)
    matched, pair_groups = [], [(-1, False)] * len(pairs)
    for index, (pair_id, (first, second)) in enumerate(zip(pair_ids, pairs)):
        candidates = pending[pair_id, second, first]
        if candidates:
            partner = candidates.popleft()
            # Fall back to source order when the dataset has no orientation tags.
            original, reverse = partner, index
            if instance_ids is not None and instance_ids[partner].endswith(("__flipped", "__reverse_negative")):
                original, reverse = index, partner
            pair_groups[original] = (len(matched), False)
            pair_groups[reverse] = (len(matched), True)
            matched.append([partner, index])
        else:
            pending[pair_id, first, second].append(index)
    singles = [index for index, (group, _) in enumerate(pair_groups) if group == -1]
    return matched, singles, pair_groups


class ReversePairBatchSampler:
    """Shuffle complete pairs and single examples while keeping partners together."""

    def __init__(self, pairs, singles, batch_size, seed, layout="mixed", *, labels=None):
        if layout == "stratified" and labels is None:
            raise ValueError("Stratified batches require training labels")
        self.labels = labels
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
        if self.layout == "stratified":
            # Stable sorting preserves the shuffle within each stratum. A single
            # round-robin pass spreads each pair type across batches, carrying
            # the offset forward so remainders do not fill the same batches.
            pairs.sort(key=lambda pair: tuple(sorted(self.labels[i] for i in pair)))
            singles.sort(key=lambda i: self.labels[i])
        if self.layout == "grouped":
            batches = self.grouped_batches(pairs, singles)
        else:
            batches = self.mixed_batches(pairs, singles)
        for index in rng.permutation(len(batches)):
            if self.layout == "stratified":
                rng.shuffle(batches[index])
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
        if self.layout in ("mixed", "stratified"):
            examples = 2 * len(self.pairs) + len(self.singles)
            return max(pair_batches, math.ceil(examples / self.batch_size))
        vacancies = pair_batches * self.batch_size - 2 * len(self.pairs)
        return pair_batches + math.ceil(max(0, len(self.singles) - vacancies) / self.batch_size)


class ConsistencyTrainer(Trainer):
    def __init__(self, *, batch_sampler, consistency_weight, consistency_mode="paired",
                 consistency_schedule="fixed", loss_function="jsd", **kwargs):
        super().__init__(**kwargs)
        self.batch_sampler = batch_sampler
        self.consistency_weight = consistency_weight
        self.consistency_mode = consistency_mode
        self.consistency_schedule = consistency_schedule
        self.loss_function = loss_function
        self.model_accepts_loss_kwargs = False
        self.reset_loss_totals()

    def reset_loss_totals(self):
        """Clear the training totals collected since the last log."""
        self.batch_count = self.pair_count = 0
        self.ce_total = self.divergence_total = self.weighted_divergence_total = 0.0

    def log(self, logs, *args, **kwargs):
        # The Trainer only knows the total loss; add its two parts to the same log entry.
        if "loss" in logs and self.batch_count:
            logs = {**logs, "ce": float(self.ce_total) / self.batch_count,
                    f"weighted_{self.loss_function}": float(self.weighted_divergence_total) / self.batch_count}
            if self.pair_count:
                logs[self.loss_function] = float(self.divergence_total) / self.pair_count
            self.reset_loss_totals()
        super().log(logs, *args, **kwargs)

    def get_train_dataloader(self):
        return self.accelerator.prepare(torch.utils.data.DataLoader(
            self.train_dataset, batch_sampler=self.batch_sampler, collate_fn=self.collate_pairs,
            pin_memory=self.args.dataloader_pin_memory,
        ))

    def collate_pairs(self, examples):
        positions = batch_pair_positions(examples)
        batch = self.data_collator(examples)
        batch["pair_positions"] = positions
        return batch

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        positions = inputs.pop("pair_positions", None)
        cross_entropy, outputs = super().compute_loss(model, inputs, return_outputs=True)
        loss = self.batch_loss(cross_entropy, outputs.logits, positions) if model.training else cross_entropy
        return (loss, outputs) if return_outputs else loss

    def batch_loss(self, cross_entropy, logits, positions):
        """Combine row-mean CE and aligned pair divergences during training."""
        weight = self.consistency_weight
        if self.consistency_schedule == "linear" and self.state.max_steps > 1:
            weight *= self.state.global_step / (self.state.max_steps - 1)

        pairs = len(positions) if positions is not None else 0
        # Each pair occupies two rows but contributes one unit to the denominator.
        units = len(logits) - pairs
        paired = self.consistency_mode == "paired"
        if paired:
            cross_entropy = cross_entropy * (len(logits) / units)
        ce_factor = 1 - weight if self.consistency_mode == "percentage" else 1.0
        weighted_divergence = 0.0
        if pairs:
            divergence = pair_divergence(logits, positions, self.loss_function)
            weighted_divergence = weight * divergence.sum() / (units if paired else pairs)
            self.pair_count += pairs
            self.divergence_total += divergence.detach().sum()
            self.weighted_divergence_total += weighted_divergence.detach()
        self.batch_count += 1
        self.ce_total += cross_entropy.detach()
        return ce_factor * cross_entropy + weighted_divergence


class DecomposedTrainer(ConsistencyTrainer):
    def get_train_dataloader(self):
        if self.batch_sampler is None:
            return Trainer.get_train_dataloader(self)
        return self.accelerator.prepare(torch.utils.data.DataLoader(
            self.train_dataset, batch_sampler=self.batch_sampler, collate_fn=self.data_collator,
            pin_memory=self.args.dataloader_pin_memory,
        ))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        positions = inputs.get("pair_positions")
        first_inputs = {key[6:]: value for key, value in inputs.items() if key.startswith("first_")}
        second_inputs = {key[7:]: value for key, value in inputs.items() if key.startswith("second_")}
        first_logits = model(**first_inputs).logits
        second_logits = model(**second_inputs).logits
        targets = torch.tensor(BINARY_TARGETS, device=labels.device, dtype=torch.long)[labels]
        cross_entropy = (torch.nn.functional.cross_entropy(first_logits, targets[:, 0])
                         + torch.nn.functional.cross_entropy(second_logits, targets[:, 1])) / 2
        logits = decomposed_log_probs(first_logits, second_logits)
        loss = self.batch_loss(cross_entropy, logits, positions) if model.training else cross_entropy
        outputs = SequenceClassifierOutput(loss=loss, logits=logits)
        return (loss, outputs) if return_outputs else loss


def train_encoder(pairs, labels, val_pairs, val_labels, config: TrainingConfig, *, trial=None, pair_ids=None,
                  val_pair_ids=None, instance_ids=None):
    """Return the best model, tokenizer, loss history and best epoch.

    With `val_pair_ids`, the loss history also holds the JSD of the validation reverse pairs.
    """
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
    if config.loss_function not in LOSS_FUNCTIONS:
        raise ValueError(f"Unknown loss function: {config.loss_function}")
    if config.consistency_mode not in CONSISTENCY_MODES:
        raise ValueError(f"Unknown consistency mode: {config.consistency_mode}")
    if config.consistency_schedule not in ("fixed", "linear"):
        raise ValueError("Unknown consistency schedule")
    if config.consistency_schedule == "linear" and (config.consistency_mode != "paired" or not config.pair_batches):
        raise ValueError("Linear scheduling requires paired mode and pair batches")
    if config.consistency_mode == "percentage" and config.consistency_weight > 1:
        raise ValueError("percentage consistency_weight must be between 0 and 1")
    if config.consistency_weight and not config.pair_batches:
        raise ValueError("Consistency loss requires pair_batches")
    pair_groups = None
    if config.pair_batches:
        if config.pair_batch_layout not in PAIR_BATCH_LAYOUTS:
            raise ValueError(f"Unknown pair batch layout: {config.pair_batch_layout}")
        if config.batch_size < 2 or pair_ids is None or len(pair_ids) != len(pairs):
            raise ValueError("Pair-aware batching requires batch size >= 2 and a pair ID for every training row")
        reverse_pairs, singles, pair_groups = find_reverse_pairs(pairs, pair_ids, instance_ids)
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
        model_id, num_labels=2 if config.decompose else len(LABELS),
        id2label={0: "NO", 1: "YES"} if config.decompose else dict(enumerate(LABELS)),
        label2id={"NO": 0, "YES": 1} if config.decompose else LABEL_TO_ID,
        problem_type="single_label_classification", trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    dataset_class = DecomposedDataset if config.decompose else PairDataset
    dataset = dataset_class(pairs, labels, tokenizer, config.max_length, pair_groups)
    val_dataset = dataset_class(val_pairs, val_labels, tokenizer, config.max_length)
    val_reverse_pairs = [] if val_pair_ids is None else find_reverse_pairs(val_pairs, val_pair_ids)[0]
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
            remove_unused_columns=not config.decompose,
        )
        trainer_options = dict(model=model, args=arguments, train_dataset=dataset, eval_dataset=val_dataset,
                               data_collator=DecomposedCollator(tokenizer) if config.decompose else DataCollatorWithPadding(tokenizer), processing_class=tokenizer,
                               compute_metrics=partial(validation_metrics, pair_positions=val_reverse_pairs, decompose=config.decompose))
        batch_sampler = None
        if config.pair_batches:
            batch_sampler = ReversePairBatchSampler(
                reverse_pairs, singles, config.batch_size, config.seed, config.pair_batch_layout,
                labels=labels,
            )
        if config.decompose or config.pair_batches:
            trainer_class = DecomposedTrainer if config.decompose else ConsistencyTrainer
            trainer = trainer_class(batch_sampler=batch_sampler, consistency_weight=config.consistency_weight,
                                    loss_function=config.loss_function, consistency_mode=config.consistency_mode,
                                    consistency_schedule=config.consistency_schedule, **trainer_options)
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
            # train_ce is unweighted; validation loss is always cross-entropy.
            loss_history.append({"epoch": train_log["epoch"], "train_loss": train_log["loss"],
                                 "train_ce": train_log.get("ce", train_log["loss"]),
                                 "train_weighted_ce": train_log.get("ce", train_log["loss"]) * (1 - config.consistency_weight if config.consistency_mode == "percentage" else 1),
                                 f"train_{config.loss_function}": train_log.get(config.loss_function),
                                 f"train_weighted_{config.loss_function}": train_log.get(f"weighted_{config.loss_function}", 0.0),
                                 "val_loss": eval_log["eval_loss"], "val_jsd": eval_log.get("eval_jsd"),
                                 "val_f1": eval_log["eval_f1"], "val_per_label": per_label})
    return trainer.model, tokenizer, loss_history, best_epoch
