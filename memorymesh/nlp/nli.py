"""Lazy-loaded CPU Cross-Encoder NLI engine using cross-encoder/nli-deberta-v3-xsmall."""

from collections import OrderedDict
from dataclasses import dataclass

import torch

from memorymesh.config import NLI_MODEL_NAME


@dataclass(frozen=True)
class NLIPrediction:
    label: str
    score: float
    probabilities: dict[str, float]


class NLIEngine:
    """CPU-only Natural Language Inference wrapper with dynamic label mapping & caching."""

    def __init__(
        self,
        model_name: str = NLI_MODEL_NAME,
        cache_size: int = 2048,
    ) -> None:
        self.model_name = model_name
        self.cache_size = cache_size
        self._tokenizer = None
        self._model = None
        self._id2label: dict[int, str] = {}
        self._cache: OrderedDict[tuple[str, str], NLIPrediction] = OrderedDict()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from huggingface_hub import snapshot_download
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            try:
                local_dir = snapshot_download(
                    repo_id=self.model_name, local_files_only=True
                )
                self._tokenizer = AutoTokenizer.from_pretrained(
                    local_dir, local_files_only=True
                )
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    local_dir, local_files_only=True
                )
            except Exception:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name
                )
            self._model.to("cpu")
            self._model.eval()
            raw_map = self._model.config.id2label
            self._id2label = {int(k): str(v).lower() for k, v in raw_map.items()}

    def predict(self, premise: str, hypothesis: str) -> NLIPrediction:
        """Predict contradiction / entailment / neutral probabilities for one pair."""
        return self.predict_batch([(premise, hypothesis)])[0]

    def predict_batch(self, pairs: list[tuple[str, str]]) -> list[NLIPrediction]:
        """Predict NLI labels for a batch of (premise, hypothesis) pairs on CPU."""
        if not pairs:
            return []

        normalized = [(p.strip(), h.strip()) for p, h in pairs]
        missing = [pair for pair in dict.fromkeys(normalized) if pair not in self._cache]

        if missing:
            self._ensure_loaded()
            assert self._tokenizer is not None and self._model is not None

            premises = [p for p, _ in missing]
            hypotheses = [h for _, h in missing]
            encoded = self._tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            with torch.inference_mode():
                logits = self._model(**encoded).logits
                probs_batch = torch.softmax(logits, dim=-1).cpu().tolist()

            for pair, probs in zip(missing, probs_batch):
                prob_dict = {
                    self._id2label[idx]: float(prob)
                    for idx, prob in enumerate(probs)
                }
                top_label = max(prob_dict, key=prob_dict.get)  # type: ignore[arg-type]
                prediction = NLIPrediction(
                    label=top_label,
                    score=prob_dict[top_label],
                    probabilities=prob_dict,
                )
                self._cache[pair] = prediction
                if len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)

        results: list[NLIPrediction] = []
        for pair in normalized:
            self._cache.move_to_end(pair)
            results.append(self._cache[pair])
        return results
