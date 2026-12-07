"""
Drop-in alternative cross-encoders for reranker experiments (evaluation only).

`load_scorer(model_id, current)` returns an object with the `predict(pairs, ...)` interface the
production `Reranker` calls, so the rest of the stack (priors, selection) stays identical.
The current model is released from the GPU first; the laptop GPU has 6 GB.
"""

import gc
from typing import Any, List, Sequence

import numpy as np
import torch

from config import settings

_QWEN_INSTRUCTION = (
    "Given a student's question about the institute, judge whether the passage from an official "
    "document answers it"
)


class Qwen3Reranker:
    """Qwen3-Reranker (causal LM judging yes/no), as documented on its model card."""

    def __init__(self, model_id: str, max_length: int = settings.reranker_max_length + 128):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device).eval()
        self.yes = self.tokenizer.convert_tokens_to_ids("yes")
        self.no = self.tokenizer.convert_tokens_to_ids("no")
        prefix = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
                  "the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix = self.tokenizer.encode(prefix, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(suffix, add_special_tokens=False)
        self.max_length = max_length

    @torch.inference_mode()
    def predict(self, pairs: Sequence[Sequence[str]], batch_size: int = 8, **_: Any) -> np.ndarray:
        batch_size = min(batch_size, 8)
        scores: List[float] = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            texts = [f"<Instruct>: {_QWEN_INSTRUCTION}\n<Query>: {q}\n<Document>: {d}" for q, d in batch]
            enc = self.tokenizer(texts, padding=False, truncation="longest_first", return_attention_mask=False,
                                 max_length=self.max_length - len(self.prefix) - len(self.suffix))
            enc["input_ids"] = [self.prefix + ids + self.suffix for ids in enc["input_ids"]]
            enc = self.tokenizer.pad(enc, padding=True, return_tensors="pt").to(self.device)
            logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :]  # last position only: saves GBs
            pair = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
            scores.extend(torch.log_softmax(pair, dim=1)[:, 1].exp().tolist())
        return np.asarray(scores)


def load_scorer(model_id: str) -> Any:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if "qwen3-reranker" in model_id.lower():
        return Qwen3Reranker(model_id)
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_id, max_length=settings.reranker_max_length,
                        device="cuda" if torch.cuda.is_available() else "cpu",
                        activation_fn=torch.nn.Sigmoid())
