"""Teacher model: a transformer fine-tuned with title and context (task P2.3).

The teacher sets the quality ceiling. Each sentence is encoded as a pair:
the first segment is "<title>. <previous sentence>", the second is the
sentence itself. Truncation trims the longer segment first, so the sentence
being judged is only cut when it alone nearly fills the token budget.
Spoilers are rare, so the loss weights the spoiler class by the inverse class
ratio in the training data.

Plain PyTorch, no Trainer: the loop is short, and every step is visible for
the blog post. All settings come from a YAML config, so each experiment is a
file rather than an edited notebook cell.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from spoiler_shield.data.schema import Example


class TeacherConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(description="Hugging Face model id or local path")
    max_length: int = 128
    batch_size: int = 32
    epochs: int = 2
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_train_examples: int | None = None
    max_eval_examples: int | None = None
    target_recall: float = 0.9
    seed: int = 0
    device: str = "auto"

    @classmethod
    def from_yaml(cls, path: str | Path) -> TeacherConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))


def pair_text(ex: Example) -> tuple[str, str]:
    """(context segment, sentence) for the tokenizer."""
    first = ". ".join(p for p in (ex.title, ex.context) if p) or "(no context)"
    return first, ex.sentence


def _device(name: str) -> str:
    import torch

    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Teacher:
    """Fine-tunes and runs a sequence-pair classifier. Fits the SpoilerModel protocol."""

    name = "teacher"

    def __init__(self, config: TeacherConfig) -> None:
        self.config = config
        self._model: Any = None
        self._tokenizer: Any = None
        self.history: list[dict[str, float]] = []

    def _encode(self, rows: Sequence[Example]) -> Any:
        firsts, seconds = zip(*(pair_text(ex) for ex in rows), strict=True)
        return self._tokenizer(
            list(firsts),
            list(seconds),
            truncation="longest_first",
            max_length=self.config.max_length,
            padding=True,
            return_tensors="pt",
        )

    def fit(self, train: Sequence[Example]) -> Teacher:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            get_linear_schedule_with_warmup,
        )

        cfg = self.config
        _seed_everything(cfg.seed)
        rows = [ex for ex in train if ex.label is not None]
        if cfg.max_train_examples is not None:
            rows = rows[: cfg.max_train_examples]
        labels = np.array([ex.label for ex in rows])
        n_pos = int(labels.sum())
        if n_pos == 0 or n_pos == len(rows):
            raise ValueError("training data needs both spoilers and non-spoilers")

        device = _device(cfg.device)
        self._tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name, num_labels=2
        ).to(device)

        # Inverse-frequency weight on the rare spoiler class.
        weight = torch.tensor([1.0, (len(rows) - n_pos) / n_pos], device=device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
        optimizer = torch.optim.AdamW(
            self._model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        steps_per_epoch = math.ceil(len(rows) / cfg.batch_size)
        total = steps_per_epoch * cfg.epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg.warmup_ratio * total), total)

        order = list(range(len(rows)))
        self._model.train()
        for epoch in range(cfg.epochs):
            random.shuffle(order)
            running, start = 0.0, time.time()
            for step in range(steps_per_epoch):
                idx = order[step * cfg.batch_size : (step + 1) * cfg.batch_size]
                batch = self._encode([rows[i] for i in idx]).to(device)
                target = torch.tensor(labels[idx], device=device)
                loss = loss_fn(self._model(**batch).logits, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                running += float(loss.detach())
            self.history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": running / steps_per_epoch,
                    "seconds": time.time() - start,
                }
            )
        self._model.eval()
        return self

    def predict_proba(self, examples: Sequence[Example]) -> NDArray[np.float64]:
        import torch

        if self._model is None:
            raise RuntimeError("call fit() before predict_proba()")
        device = next(self._model.parameters()).device
        out: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(examples), 256):
                batch = self._encode(list(examples[start : start + 256])).to(device)
                probs = torch.softmax(self._model(**batch).logits.float(), dim=-1)[:, 1]
                out.append(probs.cpu().numpy())
        return np.concatenate(out).astype(np.float64) if out else np.zeros(0)

    def save(self, out_dir: str | Path, extra: dict[str, Any] | None = None) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(out)
        self._tokenizer.save_pretrained(out)
        meta = {"config": self.config.model_dump(), "history": self.history, **(extra or {})}
        (out / "training.json").write_text(json.dumps(meta, indent=2) + "\n")
