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
# On 21 Nov 2026 gte switched its config to native Transformers 5 support (model_type "gte"), which
# Transformers 4.x cannot load. Pin the last revision that still uses the remote code.
MODEL_REVISIONS = {"gte-en-mlm-base": "5d8e84a2f6d9b819fd50fca613fae4f6ffcafa07"}
REVERSE_LABEL_IDS = [
    LABEL_TO_ID[{"BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
                 "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT"}.get(label, label)]
    for label in LABELS
]
LOSS_FUNCTIONS = ("jsd", "kld")
CONSISTENCY_TARGETS = ("current", "past")
BATCH_TYPES = ("random", "stratified")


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


def target_divergence(log_probs, target_log_probs, loss_function="jsd"):
    """Divergence of current predictions from fixed (detached) target distributions.

    JSD is symmetric. For KLD the target comes first, KL(target || current), as in distillation.
    """
    if loss_function == "kld":
        return (target_log_probs.exp() * (target_log_probs - log_probs)).sum(dim=-1)
    if loss_function != "jsd":
        raise ValueError(f"Unknown loss function: {loss_function}")
    midpoint = torch.logaddexp(log_probs, target_log_probs) - math.log(2)
    return (log_probs.exp() * (log_probs - midpoint)
            + target_log_probs.exp() * (target_log_probs - midpoint)).sum(dim=-1) / 2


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
    """Report the best validation loss so far and retain per-epoch metrics."""

    def __init__(self, trial):
        self.trial = trial
        self.val_jsd = {}
        self.val_loss = {}
        self.best_val_loss = float("inf")

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        if "eval_jsd" in metrics:
            self.val_jsd[round(state.epoch)] = metrics["eval_jsd"]
            self.trial.set_user_attr("val_jsd", dict(self.val_jsd))
        epoch = round(state.epoch)
        self.val_loss[epoch] = metrics["eval_loss"]
        self.trial.set_user_attr("val_loss", dict(self.val_loss))
        self.best_val_loss = min(self.best_val_loss, metrics["eval_loss"])
        self.trial.report(self.best_val_loss, step=epoch)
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
    weight_decay: float = 0.0
    seed: int = 42
    precision: str = "float32"
    patience: int = 3
    deterministic: bool = False
    train_limit: int | None = None  # Only used for quick tests; None means the full training set.
    warmup_ratio: float = 0.0  # Fraction of training steps used to ramp the learning rate up from 0.
    batch_type: str = "stratified"
    annealing_reference_epochs: float = 3
    annealing_weight: float = 100.0
    annealing_type: str = "linear"
    annealing_warmup_ratio: float = 1.0
    loss_function: str = "jsd"
    decompose: bool = False
    # "past": compare each prediction with a running average (EMA) of its reverse partner's
    # predictions from earlier epochs (temporal ensembling, Laine & Aila 2017) instead of the
    # partner's current prediction. "current" is the original behaviour.
    consistency_target: str = "current"
    ema_decay: float = 0.6
    target_warmup_epochs: int = 1


def annealing_warmup_steps(num_examples, batch_size, reference_epochs, warmup_ratio):
    """Calculate the ramp duration using retained original examples."""
    return math.ceil(warmup_ratio * reference_epochs * math.ceil(num_examples / batch_size))


def annealing_weight(step, warmup_steps, maximum, schedule):
    """Return the consistency weight at a zero-based optimizer step."""
    if warmup_steps == 0:
        return maximum
    progress = min(step / warmup_steps, 1.0)
    if schedule == "linear":
        return maximum * progress
    if schedule == "gaussian":
        return maximum * math.exp(-5 * (1 - progress) ** 2)
    raise ValueError(f"Unknown annealing type: {schedule}")


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, pairs, labels, tokenizer, max_length, generate_reverse=False):
        if labels is None or len(pairs) == 0 or len(pairs) != len(labels):
            raise ValueError("Training requires nonempty text pairs and one label per pair")
        if any(not isinstance(label, (int, np.integer)) or not 0 <= label < len(LABELS) for label in labels):
            raise ValueError("Training labels must be integer IDs from DataHandler")
        self.pairs, self.labels, self.tokenizer, self.max_length = pairs, labels, tokenizer, max_length
        self.generate_reverse = generate_reverse

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        first, second = self.pairs[index]
        tokens = self.tokenizer(str(first), str(second), truncation=True, max_length=self.max_length)
        tokens["labels"] = int(self.labels[index])
        if self.generate_reverse:
            tokens["row_index"] = index
            reverse = self.tokenizer(str(second), str(first), truncation=True, max_length=self.max_length)
            reverse["labels"] = REVERSE_LABEL_IDS[int(self.labels[index])]
            tokens["reverse_example"] = reverse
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
        if self.generate_reverse:
            item["reverse_example"] = {"first": reverse, "second": forward,
                                       "labels": REVERSE_LABEL_IDS[int(self.labels[index])]}
        return item


def original_training_indices(pairs, instance_ids=None, pair_ids=None):
    """Keep original rows, including unpaired examples, in source order."""
    if instance_ids is not None and len(instance_ids) != len(pairs):
        raise ValueError("Training requires one instance ID per row")
    if pair_ids is not None and len(pair_ids) != len(pairs):
        raise ValueError("Training requires one pair ID per row")
    reverse = set()
    if instance_ids is not None:
        reverse.update(i for i, identifier in enumerate(instance_ids)
                       if str(identifier).endswith(("__flipped", "__reverse_negative")))
    # For untagged inputs, identify disjoint reversed rows by source pair ID.
    if pair_ids is not None:
        matched, _, groups = find_reverse_pairs(pairs, pair_ids, instance_ids)
        for left, right in matched:
            if left not in reverse and right not in reverse:
                reverse.add(right if groups[right][1] else left)
    return [i for i in range(len(pairs)) if i not in reverse]


class GeneratedReverseCollator:
    """Expand each training example into its two directions before padding."""
    def __init__(self, collator):
        self.collator = collator

    def __call__(self, examples):
        if "reverse_example" not in examples[0]:
            return self.collator(examples)
        originals, reverses, rows = [], [], []
        for example in examples:
            example = dict(example)
            reverses.append(example.pop("reverse_example"))
            rows.append(example.pop("row_index", -1))
            originals.append(example)
        count = len(originals)
        batch = self.collator(originals + reverses)
        batch["pair_positions"] = torch.tensor([(i, i + count) for i in range(count)], dtype=torch.long)
        batch["row_indices"] = torch.tensor(rows, dtype=torch.long)
        return batch


class DecomposedCollator:
    def __init__(self, tokenizer):
        self.padding = DataCollatorWithPadding(tokenizer)

    def __call__(self, examples):
        first = self.padding([example["first"] for example in examples])
        second = self.padding([example["second"] for example in examples])
        batch = {f"first_{key}": value for key, value in first.items()}
        batch.update({f"second_{key}": value for key, value in second.items()})
        batch["labels"] = torch.tensor([example["labels"] for example in examples])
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


class StratifiedBatchSampler:
    """Shuffle examples and spread each label across batches."""

    def __init__(self, labels, batch_size, seed):
        self.labels, self.batch_size, self.seed = labels, batch_size, seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        batches = [[] for _ in range(len(self))]
        indices = list(rng.permutation(len(self.labels)))
        indices.sort(key=lambda index: self.labels[index])
        for position, index in enumerate(indices):
            batches[position % len(batches)].append(int(index))
        for index in rng.permutation(len(batches)):
            rng.shuffle(batches[index])
            yield batches[index]

    def __len__(self):
        return math.ceil(len(self.labels) / self.batch_size)


class ConsistencyTrainer(Trainer):
    def __init__(self, *, batch_sampler, annealing_weight, annealing_type, annealing_steps,
                 loss_function="jsd", consistency_target="current", ema_decay=0.6, target_warmup_epochs=1,
                 **kwargs):
        super().__init__(**kwargs)
        self.batch_sampler = batch_sampler
        self.annealing_weight = annealing_weight
        self.annealing_type = annealing_type
        self.annealing_steps = annealing_steps
        self.loss_function = loss_function
        self.consistency_target = consistency_target
        self.ema_decay = ema_decay
        self.target_warmup_epochs = target_warmup_epochs
        # Running average of predicted probabilities per training row and direction (0 = original,
        # 1 = generated reverse), and how often each was updated. Created on first use.
        self.past_probs = self.past_updates = None
        self.model_accepts_loss_kwargs = False
        self.reset_loss_totals()

    def past_log_probs(self, rows):
        """Bias-corrected running averages for `rows`, shape (rows, 2, labels), and which exist yet."""
        if self.past_probs is None:
            return None, torch.zeros(len(rows), dtype=torch.bool, device=rows.device)
        updates = self.past_updates[rows]
        correction = 1 - self.ema_decay ** updates.clamp(min=1).float()
        probs = self.past_probs[rows] / correction[:, None, None]
        return probs.clamp(min=1e-12).log(), updates > 0

    def update_past(self, rows, logits, positions):
        probs = logits.detach().float().softmax(dim=-1)
        if self.past_probs is None:
            size = len(self.train_dataset)
            self.past_probs = torch.zeros(size, 2, probs.shape[-1], device=probs.device)
            self.past_updates = torch.zeros(size, dtype=torch.long, device=probs.device)
        both = torch.stack((probs[positions[:, 0]], probs[positions[:, 1]]), dim=1)
        self.past_probs[rows] = self.ema_decay * self.past_probs[rows] + (1 - self.ema_decay) * both
        self.past_updates[rows] += 1

    def past_divergence(self, logits, positions, past):
        """Current prediction of each direction vs the label-swapped past of the other, averaged."""
        log_probs = logits.float().log_softmax(dim=-1)
        forward = target_divergence(log_probs[positions[:, 0]], past[:, 1][:, REVERSE_LABEL_IDS],
                                    self.loss_function)
        backward = target_divergence(log_probs[positions[:, 1]], past[:, 0][:, REVERSE_LABEL_IDS],
                                     self.loss_function)
        return (forward + backward) / 2

    def reset_loss_totals(self):
        """Clear the training totals collected since the last log."""
        self.batch_count = self.pair_count = 0
        self.ce_total = self.divergence_total = self.weighted_divergence_total = 0.0
        self.annealing_weight_total = 0.0

    def log(self, logs, *args, **kwargs):
        # The Trainer only knows the total loss; add its two parts to the same log entry.
        if "loss" in logs and self.batch_count:
            logs = {**logs, "ce": float(self.ce_total) / self.batch_count,
                    "annealing_weight": self.annealing_weight_total / self.batch_count,
                    f"weighted_{self.loss_function}": float(self.weighted_divergence_total) / self.batch_count}
            if self.pair_count:
                logs[self.loss_function] = float(self.divergence_total) / self.pair_count
            self.reset_loss_totals()
        super().log(logs, *args, **kwargs)

    def get_train_dataloader(self):
        if self.batch_sampler is None:
            return Trainer.get_train_dataloader(self)
        return self.accelerator.prepare(torch.utils.data.DataLoader(
            self.train_dataset, batch_sampler=self.batch_sampler, collate_fn=self.data_collator,
            pin_memory=self.args.dataloader_pin_memory,
        ))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        positions = inputs.pop("pair_positions", None)
        rows = inputs.pop("row_indices", None)
        cross_entropy, outputs = super().compute_loss(model, inputs, return_outputs=True)
        loss = (self.batch_loss(cross_entropy, outputs.logits, positions, rows) if model.training
                else cross_entropy)
        return (loss, outputs) if return_outputs else loss

    def batch_loss(self, cross_entropy, logits, positions, rows=None):
        """Combine row-mean CE and aligned pair divergences during training."""
        weight = annealing_weight(self.state.global_step, self.annealing_steps,
                                  self.annealing_weight, self.annealing_type)
        self.annealing_weight_total += weight

        if positions is None or len(positions) * 2 != len(logits):
            raise ValueError("Every training example must have a generated reverse")
        pairs = len(positions)
        cross_entropy = 2 * cross_entropy
        divergence = pair_divergence(logits, positions, self.loss_function)
        term = divergence
        if self.consistency_target == "past" and rows is not None:
            rows = rows.to(logits.device)
            if self.state.epoch >= self.target_warmup_epochs:
                # Read the targets before this batch updates them, so they come from earlier epochs.
                past, seen = self.past_log_probs(rows)
                if past is not None and seen.any():
                    term = torch.where(seen, self.past_divergence(logits, positions, past), divergence)
            self.update_past(rows, logits, positions)
        # The logged divergence stays the current-pair one, so runs remain comparable.
        weighted_divergence = weight * term.mean()
        self.pair_count += pairs
        self.divergence_total += divergence.detach().sum()
        self.weighted_divergence_total += weighted_divergence.detach()
        self.batch_count += 1
        self.ce_total += cross_entropy.detach()
        return cross_entropy + weighted_divergence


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
    if not math.isfinite(config.annealing_weight) or config.annealing_weight < 0:
        raise ValueError("annealing_weight must be finite and nonnegative")
    if not math.isfinite(config.annealing_reference_epochs) or config.annealing_reference_epochs <= 0:
        raise ValueError("annealing_reference_epochs must be finite and positive")
    if not math.isfinite(config.annealing_warmup_ratio) or not 0 <= config.annealing_warmup_ratio <= 1:
        raise ValueError("annealing_warmup_ratio must be between 0 and 1")
    if config.annealing_type not in ("linear", "gaussian"):
        raise ValueError("Unknown annealing type")
    if config.loss_function not in LOSS_FUNCTIONS:
        raise ValueError(f"Unknown loss function: {config.loss_function}")
    if config.batch_type not in BATCH_TYPES:
        raise ValueError(f"Unknown batch type: {config.batch_type}")
    if config.consistency_target not in CONSISTENCY_TARGETS:
        raise ValueError(f"consistency_target must be one of {', '.join(CONSISTENCY_TARGETS)}")
    if config.consistency_target == "past":
        if config.decompose:
            raise ValueError("The past consistency target does not support decompose yet")
        if not 0 <= config.ema_decay < 1 or config.target_warmup_epochs < 0:
            raise ValueError("ema_decay must be in [0, 1) and target_warmup_epochs nonnegative")
    keep = original_training_indices(pairs, instance_ids, pair_ids)
    pairs = [pairs[i] for i in keep]
    labels = [labels[i] for i in keep]
    if not pairs:
        raise ValueError("Training requires at least one original row")
    if config.deterministic:
        enable_full_determinism(config.seed)
    else:
        set_seed(config.seed)
    model_id = MODEL_IDS[config.model]
    trust_remote_code = config.model == "gte-en-mlm-base"
    revision = MODEL_REVISIONS.get(config.model)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=revision, num_labels=2 if config.decompose else len(LABELS),
        id2label={0: "NO", 1: "YES"} if config.decompose else dict(enumerate(LABELS)),
        label2id={"NO": 0, "YES": 1} if config.decompose else LABEL_TO_ID,
        problem_type="single_label_classification", trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    dataset_class = DecomposedDataset if config.decompose else PairDataset
    dataset = dataset_class(pairs, labels, tokenizer, config.max_length, generate_reverse=True)
    val_dataset = dataset_class(val_pairs, val_labels, tokenizer, config.max_length)
    val_reverse_pairs = [] if val_pair_ids is None else find_reverse_pairs(val_pairs, val_pair_ids)[0]
    # Checkpoints are temporary; the best weights are loaded before cleanup.
    with TemporaryDirectory(prefix="dico_training_") as temporary_dir:
        arguments = TrainingArguments(
            output_dir=temporary_dir, num_train_epochs=config.epochs,
            per_device_train_batch_size=config.batch_size,
            gradient_accumulation_steps=1,
            learning_rate=config.learning_rate, weight_decay=config.weight_decay,
            warmup_ratio=config.warmup_ratio, seed=config.seed, data_seed=config.seed, full_determinism=config.deterministic,
            fp16=config.precision == "float16", bf16=config.precision == "bfloat16",
            save_strategy="epoch", save_total_limit=2, report_to="none", logging_strategy="epoch",
            eval_strategy="epoch", per_device_eval_batch_size=config.batch_size,
            load_best_model_at_end=True, metric_for_best_model="eval_f1", greater_is_better=True,
            remove_unused_columns=False,
        )
        trainer_options = dict(model=model, args=arguments, train_dataset=dataset, eval_dataset=val_dataset,
                               data_collator=GeneratedReverseCollator(DecomposedCollator(tokenizer) if config.decompose else DataCollatorWithPadding(tokenizer)), processing_class=tokenizer,
                               compute_metrics=partial(validation_metrics, pair_positions=val_reverse_pairs, decompose=config.decompose))
        batch_sampler = None
        if config.batch_type == "stratified":
            batch_sampler = StratifiedBatchSampler(labels, config.batch_size, config.seed)
        trainer_class = DecomposedTrainer if config.decompose else ConsistencyTrainer
        steps = annealing_warmup_steps(len(dataset), config.batch_size, config.annealing_reference_epochs,
                                      config.annealing_warmup_ratio)
        if arguments.world_size != 1 or arguments.n_gpu > 1:
            raise ValueError("Annealing currently supports only single-device training")
        if trial is not None:
            trial.set_user_attr("annealing_warmup_steps", steps)
        trainer = trainer_class(batch_sampler=batch_sampler, annealing_weight=config.annealing_weight,
                                annealing_type=config.annealing_type, annealing_steps=steps,
                                loss_function=config.loss_function,
                                **({} if config.decompose else dict(
                                    consistency_target=config.consistency_target, ema_decay=config.ema_decay,
                                    target_warmup_epochs=config.target_warmup_epochs)),
                                **trainer_options)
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
                                 "annealing_weight": train_log["annealing_weight"],
                                 "train_ce": train_log.get("ce", train_log["loss"]),
                                 "train_weighted_ce": train_log.get("ce", train_log["loss"]),
                                 f"train_{config.loss_function}": train_log.get(config.loss_function),
                                 f"train_weighted_{config.loss_function}": train_log.get(f"weighted_{config.loss_function}", 0.0),
                                 "val_loss": eval_log["eval_loss"], "val_jsd": eval_log.get("eval_jsd"),
                                 "val_f1": eval_log["eval_f1"], "val_per_label": per_label})
    return trainer.model, tokenizer, loss_history, best_epoch
