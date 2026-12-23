"""Layer 5: character n-gram language-model baseline.

- Trained ONLY on the training split (id % 10 not in {3, 4}); never on the
  held-out test inscriptions (id % 10 == 3) used by the benchmark.
- Interpolated add-k smoothing over character n-gram orders 1..order.
- Known-length gaps: fill left-to-right with the highest-probability next
  character under the LM.
- Unknown-length gaps: generate greedy continuations of length 1..L_max and
  pick the length that best explains BOTH the inserted characters (left
  context) and the characters that originally followed the gap (right
  context).

This is a classical baseline, NOT Aeneas. It reads the benchmark instances
written by evaluation/make_benchmark.py so every baseline is scored on the
exact same damaged texts and truths.
"""

import argparse
import collections
import csv
import json
import math
from pathlib import Path
import pickle
import re
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import character_error_rate, exact_match  # noqa: E402
from evaluation.make_benchmark import normalise_text  # noqa: E402

BOS = "\x02"  # begin-of-text padding symbol (only ever appears in contexts)
EOS = "\x03"  # end-of-text symbol (predicted once per text)
TRAIN_EXCLUDED_MODS = (3, 4)  # official split: 3 = test, 4 = valid


class CharNgramLM:
    """Interpolated add-k character n-gram language model."""

    def __init__(self, active_order=5, max_order=None, add_k=0.1, lam=0.7):
        self.active_order = active_order
        self.max_order = max_order or active_order
        if self.active_order > self.max_order:
            raise ValueError("active_order cannot exceed max_order")
        self.add_k = add_k
        self.lam = lam
        self.counts = None  # counts[o][ngram_string] for o = 1..max_order
        self.symbols = None  # predictable symbols: observed chars + EOS
        self.candidates = None  # characters allowed inside a gap (no EOS)

    # ---- training ------------------------------------------------------
    def fit(self, texts):
        """Count n-grams on training texts (already normalised)."""
        counts = [collections.Counter() for _ in range(self.max_order + 1)]
        observed = set()
        pad = BOS * (self.max_order - 1)
        for text in texts:
            observed.update(text)
            seq = pad + text + EOS
            for order in range(1, self.max_order + 1):
                counter = counts[order]
                # Every position i closes one n-gram of length `order`.
                for i in range(order - 1, len(seq)):
                    counter[seq[i - order + 1:i + 1]] += 1
        self.counts = counts
        self.symbols = sorted(observed) + [EOS]
        self.candidates = sorted(observed)
        return self

    # ---- persistence ---------------------------------------------------
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "max_order": self.max_order,
                "counts": self.counts,
                "symbols": self.symbols,
                "candidates": self.candidates,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path, active_order, add_k, lam):
        with open(path, "rb") as f:
            data = pickle.load(f)
        lm = cls(active_order=active_order, max_order=data["max_order"],
                 add_k=add_k, lam=lam)
        lm.counts = data["counts"]
        lm.symbols = data["symbols"]
        lm.candidates = data["candidates"]
        return lm

    # ---- probabilities -------------------------------------------------
    def _tail(self, text):
        """Last max_order-1 symbols of `text`, left-padded with BOS."""
        if self.max_order == 1:
            return ""
        return (BOS * (self.max_order - 1) + text)[-(self.max_order - 1):]

    def prob_symbol(self, symbol, context, order=None):
        """Interpolated P(symbol | context) using orders 1..`order`.

        For each order o, P_o = (count(ctx+sym)+k)/(count(ctx)+k*|V|).
        Then p = lam*p_o + (1-lam)*p_(o-1), starting from uniform.
        """
        order = order or self.active_order
        vocab_size = len(self.symbols)
        p = 1.0 / vocab_size  # order 0: uniform
        for o in range(1, order + 1):
            ctx = context[-(o - 1):] if o > 1 else ""
            counter = self.counts[o]
            total = sum(counter.get(ctx + s, 0) for s in self.symbols)
            p_o = (counter.get(ctx + symbol, 0) + self.add_k) / (
                total + self.add_k * vocab_size)
            p = self.lam * p_o + (1.0 - self.lam) * p
        return p

    def next_char_distribution(self, context, order=None):
        """Interpolated distribution over all predictable symbols."""
        order = order or self.active_order
        vocab_size = len(self.symbols)
        dist = {symbol: 1.0 / vocab_size for symbol in self.symbols}
        for o in range(1, order + 1):
            ctx = context[-(o - 1):] if o > 1 else ""
            counter = self.counts[o]
            total = sum(counter.get(ctx + s, 0) for s in self.symbols)
            denom = total + self.add_k * vocab_size
            for symbol in self.symbols:
                p_o = (counter.get(ctx + symbol, 0) + self.add_k) / denom
                dist[symbol] = self.lam * p_o + (1.0 - self.lam) * dist[symbol]
        return dist

    def best_char(self, context, order=None):
        """Highest-probability next character (EOS excluded)."""
        dist = self.next_char_distribution(context, order)
        return max(self.candidates, key=dist.get)

    def score_text(self, text, order=None):
        """Return (total_logprob, n_predictions, perplexity) for `text`."""
        order = order or self.active_order
        context = BOS * (self.max_order - 1)
        total_logprob = 0.0
        n_symbols = 0
        for symbol in text + EOS:
            total_logprob += math.log(
                self.prob_symbol(symbol, context, order))
            n_symbols += 1
            context = (context + symbol)[-(self.max_order - 1):] \
                if self.max_order > 1 else ""
        return total_logprob, n_symbols, math.exp(-total_logprob / n_symbols)

    # ---- gap filling ---------------------------------------------------
    def fill_known_gap(self, prefix, gap_size, order=None):
        """Greedy left-to-right fill of a gap with a known character count."""
        order = order or self.active_order
        context = self._tail(prefix)
        output = []
        for _ in range(gap_size):
            char = self.best_char(context, order)
            output.append(char)
            context = (context + char)[-(self.max_order - 1):] \
                if self.max_order > 1 else ""
        return "".join(output)

    def fill_unknown_gap(self, prefix, suffix, max_gap_len=20, order=None):
        """Choose gap length k in 1..max_gap_len.

        For each k we greedily generate k characters from the left context.
        We then score: log P(generated | prefix) + log P(first right-window
        chars of suffix | prefix + generated) and keep the best k.
        """
        order = order or self.active_order
        right_window = max(1, order - 1)
        right_chars = suffix[:right_window]
        generated = ""
        context = self._tail(prefix)
        left_logprob = 0.0
        best_score = -float("inf")
        best_gap = ""
        for _ in range(max_gap_len):
            char = self.best_char(context, order)
            left_logprob += math.log(self.prob_symbol(char, context, order))
            generated += char
            context = (context + char)[-(self.max_order - 1):] \
                if self.max_order > 1 else ""
            right_context = self._tail(prefix + generated)
            right_logprob = 0.0
            for j, right_char in enumerate(right_chars):
                right_logprob += math.log(
                    self.prob_symbol(right_char, right_context, order))
                right_context = self._tail(
                    prefix + generated + right_chars[:j + 1])
            total = left_logprob + right_logprob
            if total > best_score:
                best_score = total
                best_gap = generated
        return best_gap

    def restore(self, damaged_text, gap_type, max_gap_len=20, order=None):
        """Restore the single gap in `damaged_text` ('?' run or single '#')."""
        if gap_type == "known":
            start = damaged_text.index("?")
            end = start
            while end < len(damaged_text) and damaged_text[end] == "?":
                end += 1
            gap_size = end - start
            fill = self.fill_known_gap(damaged_text[:start], gap_size, order)
            return damaged_text[:start] + fill + damaged_text[end:]
        if gap_type == "unknown":
            start = damaged_text.index("#")
            fill = self.fill_unknown_gap(
                damaged_text[:start], damaged_text[start + 1:],
                max_gap_len=max_gap_len, order=order)
            return damaged_text[:start] + fill + damaged_text[start + 1:]
        raise ValueError(f"Unknown gap_type: {gap_type}")


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    return sum(values) / len(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(PROJECT_ROOT / "data" / "led.json"))
    parser.add_argument("--instances", default=str(
        PROJECT_ROOT / "results" / "latin_benchmark_instances.csv"))
    parser.add_argument("--aeneas-results", default=str(
        PROJECT_ROOT / "results" / "latin_restoration.csv"))
    parser.add_argument("--output", default=str(
        PROJECT_ROOT / "results" / "baseline_restoration.csv"))
    parser.add_argument("--perplexity-output", default=str(
        PROJECT_ROOT / "results" / "baseline_perplexity.csv"))
    # Layer 14b: write legacy whole-text-only table by default so re-running
    # this script cannot overwrite results/restoration_comparison.csv (owned by
    # scripts/compute_latin_gap_span_cer.py).
    parser.add_argument("--comparison-output", default=str(
        PROJECT_ROOT / "results" / "restoration_comparison_whole_text_only.csv"))
    parser.add_argument("--cache", default=str(
        PROJECT_ROOT / "results" / "cache" / "char_ngram.pkl"))
    parser.add_argument("--order", type=int, default=5)
    parser.add_argument("--max-order", type=int, default=6)
    parser.add_argument("--add-k", type=float, default=0.1)
    parser.add_argument("--lam", type=float, default=0.7)
    parser.add_argument("--max-gap-len", type=int, default=20)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    records = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    train_ids = {r["id"] for r in records if r["id"] % 10 not in TRAIN_EXCLUDED_MODS}
    test_ids = {r["id"] for r in records if r["id"] % 10 == 3}
    assert train_ids.isdisjoint(test_ids), "train/test overlap!"
    train_texts = [normalise_text(r["text"]) for r in records
                   if r["id"] % 10 not in TRAIN_EXCLUDED_MODS]
    train_texts = [t for t in train_texts if t]
    print(f"[train] {len(train_texts)} training inscriptions "
          f"({len(test_ids)} test ids strictly excluded)")

    cache = Path(args.cache)
    if cache.exists() and not args.rebuild:
        lm = CharNgramLM.load(cache, args.order, args.add_k, args.lam)
        print(f"[cache] loaded n-gram counts from {cache}")
    else:
        t0 = time.perf_counter()
        lm = CharNgramLM(active_order=args.order, max_order=args.max_order,
                         add_k=args.add_k, lam=args.lam).fit(train_texts)
        lm.save(cache)
        print(f"[fit] built/orders=1..{lm.max_order} in "
              f"{time.perf_counter() - t0:.1f}s; cached at {cache}")

    # Perplexity on held-out benchmark truths (one row per unique inscription).
    instances = read_csv(args.instances)
    unique_truths = {}
    for row in instances:
        unique_truths.setdefault(int(row["id"]), (row["record_number"], row["truth"]))
    print(f"[perplexity] {len(unique_truths)} held-out inscriptions")
    ppl_by_order = []
    for order in range(3, lm.max_order + 1):
        total_logprob, n_symbols, _ = 0.0, 0, 0
        for _, truth in unique_truths.values():
            lp, n, _ = lm.score_text(truth, order=order)
            total_logprob += lp
            n_symbols += n
        aggregate_ppl = math.exp(-total_logprob / n_symbols)
        ppl_by_order.append({"order": order, "n_inscriptions": len(unique_truths),
                             "n_symbols": n_symbols,
                             "perplexity": round(aggregate_ppl, 4)})
        print(f"  order={order}: held-out perplexity = {aggregate_ppl:.3f}")
    write_csv(Path(args.perplexity_output).with_name("perplexity_by_order.csv"),
              ppl_by_order)
    per_inscription = []
    for record_id, (record_number, truth) in unique_truths.items():
        lp, n, ppl = lm.score_text(truth)
        per_inscription.append({
            "id": record_id, "record_number": record_number, "order": args.order,
            "n_symbols": n, "total_logprob": round(lp, 6),
            "perplexity": round(ppl, 4),
        })
    write_csv(args.perplexity_output, per_inscription)

    # Restoration on the exact same benchmark instances as Aeneas.
    t0 = time.perf_counter()
    baseline_rows = []
    for row in instances:
        prediction = lm.restore(
            row["damaged_text"], row["gap_type"],
            max_gap_len=args.max_gap_len)
        baseline_rows.append({
            "id": int(row["id"]), "record_number": row["record_number"],
            "gap_size": int(row["gap_size"]), "gap_type": row["gap_type"],
            "gap_start": int(row["gap_start"]), "gap_truth": row["gap_truth"],
            "truth": row["truth"], "prediction": prediction,
            "cer": round(character_error_rate(row["truth"], prediction), 6),
            "exact_match": int(exact_match(row["truth"], prediction)),
            "baseline": "char_ngram", "order": args.order,
            "add_k": args.add_k, "lam": args.lam,
        })
    write_csv(args.output, baseline_rows)
    print(f"[restore] {len(baseline_rows)} instances in "
          f"{time.perf_counter() - t0:.1f}s -> {args.output}")

    # One comparison table: Aeneas vs character n-gram baseline.
    aeneas_rows = read_csv(args.aeneas_results)
    systems = {"aeneas_beam1": aeneas_rows, "char_ngram": baseline_rows}
    comparison = []
    gap_sizes = sorted({int(r["gap_size"]) for r in baseline_rows})
    for system, rows in systems.items():
        for gap_type in ("known", "unknown"):
            for gap_size in gap_sizes:
                subset = [r for r in rows if int(r["gap_size"]) == gap_size
                          and r["gap_type"] == gap_type]
                comparison.append({
                    "system": system, "gap_size": gap_size,
                    "gap_type": gap_type, "n": len(subset),
                    "mean_cer": round(mean([float(r["cer"]) for r in subset]), 6),
                    "exact_match_rate": round(
                        mean([float(r["exact_match"]) for r in subset]), 6),
                })
    write_csv(args.comparison_output, comparison)
    print("\n=== Mean CER comparison: Aeneas (beam=1) vs char n-gram ===")
    for gap_type in ("known", "unknown"):
        print(f"-- {gap_type} gap --")
        print(f"{'gap_size':>8} | {'aeneas':>10} | {'char_ngram':>10} | {'n':>4}")
        for gap_size in gap_sizes:
            a = next(c for c in comparison if c["system"] == "aeneas_beam1"
                     and c["gap_size"] == gap_size and c["gap_type"] == gap_type)
            b = next(c for c in comparison if c["system"] == "char_ngram"
                     and c["gap_size"] == gap_size and c["gap_type"] == gap_type)
            print(f"{gap_size:>8} | {a['mean_cer']:>10.4f} | "
                  f"{b['mean_cer']:>10.4f} | {a['n']:>4}")
    print(f"\n[saved] {args.comparison_output}")


if __name__ == "__main__":
    main()
