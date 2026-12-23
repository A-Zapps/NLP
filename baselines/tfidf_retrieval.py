"""Layer 5: TF-IDF over character n-grams + cosine similarity retrieval.

The index is built ONLY on training inscriptions. Documents are represented
by sublinear TF-IDF weights over character n-grams (default 3..5) and
L2-normalised, so the dot product of two rows is their cosine similarity.

Standalone use builds/loads the index and prints a few sanity-check
neighbours for one training text:
    python baselines/tfidf_retrieval.py --query-id 251446
Layer 6 imports `TfidfCharRetriever` to compare retrieval against Aeneas.
"""

import argparse
from array import array
from collections import Counter
import json
import math
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.make_benchmark import normalise_text  # noqa: E402


class TfidfCharRetriever:
    """Sparse TF-IDF retriever over character n-grams."""

    def __init__(self, ngram_range=(3, 5), min_df=2):
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.n_docs = 0
        self.vocab = {}  # ngram string -> column index
        self.idf = None  # numpy array aligned with vocab columns
        self.matrix = None  # scipy CSR matrix, rows L2-normalised

    def _ngram_counts(self, text):
        """Character n-gram counts inside one document."""
        lo, hi = self.ngram_range
        counts = Counter()
        for n in range(lo, hi + 1):
            for i in range(len(text) - n + 1):
                counts[text[i:i + n]] += 1
        return counts

    def fit(self, texts):
        """Build the TF-IDF index from normalised training texts."""
        self.n_docs = len(texts)
        t0 = time.perf_counter()

        # Pass 1: document frequency, then keep terms seen in >= min_df docs.
        doc_freq = Counter()
        for text in texts:
            doc_freq.update(self._ngram_counts(text).keys())
        kept_terms = sorted(
            term for term, df in doc_freq.items() if df >= self.min_df)
        self.vocab = {term: idx for idx, term in enumerate(kept_terms)}
        self.idf = np.array([
            math.log((1 + self.n_docs) / (1 + doc_freq[term])) + 1.0
            for term in kept_terms
        ], dtype=np.float32)
        print(f"[tfidf] pass 1: {len(doc_freq)} distinct n-grams -> "
              f"{len(kept_terms)} kept (min_df={self.min_df}) "
              f"in {time.perf_counter() - t0:.1f}s")

        # Pass 2: build the sparse matrix row by row in compact arrays.
        t1 = time.perf_counter()
        indptr = array("I", [0])
        indices = array("I")
        values = array("f")
        for text in texts:
            weights = {}
            for term, count in self._ngram_counts(text).items():
                col = self.vocab.get(term)
                if col is None:
                    continue
                tf = 1.0 + math.log(count)  # sublinear term frequency
                weights[col] = tf * float(self.idf[col])
            norm = math.sqrt(sum(w * w for w in weights.values()))
            for col in sorted(weights):
                indices.append(col)
                values.append(weights[col] / norm if norm > 0 else 0.0)
            indptr.append(len(indices))

        self.matrix = sparse.csr_matrix(
            (
                np.frombuffer(values, dtype=np.float32).copy(),
                np.frombuffer(indices, dtype=np.uint32).copy(),
                np.frombuffer(indptr, dtype=np.uint32).copy(),
            ),
            shape=(self.n_docs, len(self.vocab)),
        )
        print(f"[tfidf] pass 2: matrix {self.matrix.shape}, "
              f"nnz={self.matrix.nnz} in {time.perf_counter() - t1:.1f}s")
        return self

    def transform(self, text):
        """L2-normalised TF-IDF row for one query string."""
        weights = {}
        for term, count in self._ngram_counts(text).items():
            col = self.vocab.get(term)
            if col is None:
                continue
            tf = 1.0 + math.log(count)
            weights[col] = tf * float(self.idf[col])
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm == 0:
            return sparse.csr_matrix((1, len(self.vocab)), dtype=np.float32)
        cols = sorted(weights)
        data = np.array([weights[c] / norm for c in cols], dtype=np.float32)
        indptr = np.array([0, len(cols)], dtype=np.int32)
        return sparse.csr_matrix(
            (data, np.array(cols, dtype=np.int32), indptr),
            shape=(1, len(self.vocab)),
        )

    def search(self, text, top_k=20, exclude_indices=()):
        """Return [(doc_index, cosine_similarity)] sorted by score desc."""
        query = self.transform(text)
        scores = np.asarray(self.matrix.dot(query.T).todense()).ravel()
        for idx in exclude_indices:
            if 0 <= idx < len(scores):
                scores[idx] = -np.inf
        top_k = min(top_k, len(scores))
        top_idx = np.argpartition(-scores, top_k - 1)[:top_k]
        top_idx = top_idx[np.argsort(-scores[top_idx], kind="stable")]
        return [(int(i), float(scores[i])) for i in top_idx]

    # ---- persistence so evaluation does not rebuild the index each time ----
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(str(path) + ".npz", self.matrix)
        with open(str(path) + ".meta.pkl", "wb") as f:
            pickle.dump({
                "ngram_range": self.ngram_range, "min_df": self.min_df,
                "n_docs": self.n_docs, "vocab": self.vocab, "idf": self.idf,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        path = Path(path)
        with open(str(path) + ".meta.pkl", "rb") as f:
            meta = pickle.load(f)
        obj = cls(ngram_range=meta["ngram_range"], min_df=meta["min_df"])
        obj.n_docs = meta["n_docs"]
        obj.vocab = meta["vocab"]
        obj.idf = meta["idf"]
        obj.matrix = sparse.load_npz(str(path) + ".npz")
        return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(PROJECT_ROOT / "data" / "led.json"))
    parser.add_argument("--index", default=str(
        PROJECT_ROOT / "results" / "cache" / "tfidf_char35"))
    parser.add_argument("--query-id", type=int, default=251446)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    records = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    train_records = [r for r in records if r["id"] % 10 not in (3, 4)]
    index_path = Path(args.index)
    if index_path.with_suffix(".npz").exists() and not args.rebuild:
        retriever = TfidfCharRetriever.load(index_path)
        print(f"[tfidf] loaded index from {index_path}*")
    else:
        texts = [normalise_text(r["text"]) for r in train_records]
        retriever = TfidfCharRetriever(ngram_range=(3, 5), min_df=2).fit(texts)
        retriever.save(index_path)
        print(f"[tfidf] saved index to {index_path}*")

    query = next(r for r in train_records if r["id"] == args.query_id)
    query_text = normalise_text(query["text"])
    query_idx = next(i for i, r in enumerate(train_records) if r["id"] == args.query_id)
    hits = retriever.search(query_text, top_k=4, exclude_indices=[query_idx])
    print(f"\nquery id={query['id']}: {query_text[:100]}")
    for rank, (doc_idx, score) in enumerate(hits, start=1):
        record = train_records[doc_idx]
        print(f"  #{rank} id={record['id']} score={score:.4f} "
              f"text={normalise_text(record['text'])[:80]!r}")


if __name__ == "__main__":
    main()
