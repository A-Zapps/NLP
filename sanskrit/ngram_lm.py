"""Layer 9: fast character n-gram LM for Sanskrit.

This is our OWN classical baseline, NOT Aeneas.

It reuses the Layer 5 `CharNgramLM` (interpolated add-k smoothing, BOS/EOS
padding) and only caches prefix totals so every probability lookup is
O(order) instead of O(order * vocabulary).  The probabilities are identical
to the parent class; `tests/test_sanskrit_ngram.py` checks that.
"""

import collections
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.char_ngram import BOS, CharNgramLM  # noqa: E402

SANSKRIT_MODEL_LABEL = "sanskrit_char_ngram (own model, NOT Aeneas)"


def normalise_sanskrit_text(text):
    """Replace corpus gap markers (#) by spaces and collapse whitespace."""
    return re.sub(r"\s+", " ", text.replace("#", " ")).strip()


class FastCharNgramLM(CharNgramLM):
    """CharNgramLM with cached prefix totals (identical probabilities)."""

    def __init__(self, active_order=5, max_order=None, add_k=0.1, lam=0.7):
        super().__init__(active_order=active_order, max_order=max_order,
                         add_k=add_k, lam=lam)
        self.prefix_totals = None  # prefix_totals[o][context] = total count

    def fit(self, texts):
        super().fit(texts)
        self._build_prefix_totals()
        return self

    def _build_prefix_totals(self):
        totals = [collections.Counter() for _ in range(self.max_order + 1)]
        for order in range(1, self.max_order + 1):
            counter = totals[order]
            for ngram, count in self.counts[order].items():
                # BOS is padding, never a predictable symbol, so the
                # reference `sum over self.symbols` never counts it.
                if ngram[-1] == BOS:
                    continue
                counter[ngram[:-1]] += count
        self.prefix_totals = totals

    @classmethod
    def from_char_ngram(cls, lm):
        fast = cls(active_order=lm.active_order, max_order=lm.max_order,
                   add_k=lm.add_k, lam=lm.lam)
        fast.counts = lm.counts
        fast.symbols = lm.symbols
        fast.candidates = lm.candidates
        fast._build_prefix_totals()
        return fast

    @classmethod
    def load(cls, path, active_order, add_k, lam):
        lm = CharNgramLM.load(path, active_order, add_k, lam)
        return cls.from_char_ngram(lm)

    def prob_symbol(self, symbol, context, order=None):
        order = order or self.active_order
        vocab_size = len(self.symbols)
        p = 1.0 / vocab_size
        for o in range(1, order + 1):
            ctx = context[-(o - 1):] if o > 1 else ""
            total = self.prefix_totals[o].get(ctx, 0)
            p_o = (self.counts[o].get(ctx + symbol, 0) + self.add_k) / (
                total + self.add_k * vocab_size)
            p = self.lam * p_o + (1.0 - self.lam) * p
        return p

    def next_char_distribution(self, context, order=None):
        order = order or self.active_order
        vocab_size = len(self.symbols)
        dist = {symbol: 1.0 / vocab_size for symbol in self.symbols}
        for o in range(1, order + 1):
            ctx = context[-(o - 1):] if o > 1 else ""
            counter = self.counts[o]
            total = self.prefix_totals[o].get(ctx, 0)
            denom = total + self.add_k * vocab_size
            for symbol in self.symbols:
                p_o = (counter.get(ctx + symbol, 0) + self.add_k) / denom
                dist[symbol] = self.lam * p_o + (1.0 - self.lam) * dist[symbol]
        return dist
