"""Plain-dictionary wrappers around Aeneas's three inference functions.

Output shapes come from the real library result objects (see
docs/schema_report.md, Section 5) and are produced with `build_json()` so the
keys match the official restore.json / attribute.json / contextualize.json.

All functions reuse the single cached bundle from model_loader.get_resources();
calling three functions in a row never reloads the checkpoint.
"""

from functools import lru_cache
import math

import jax
import jax.numpy as jnp
import numpy as np

from backend.model_loader import get_resources
from predictingthepast.eval import inference
from predictingthepast.util import eval as eval_util
from predictingthepast.util import region_names

# Defaults copied from inference_example.py flags / inference.py constants.
DEFAULT_BEAM_WIDTH = 100
DEFAULT_TEMPERATURE = 1.0
DEFAULT_UNK_MAX_LEN = 15  # inference_example.py --max_restoration_len default


def attribute(text: str) -> dict:
    """Return region/province predictions, date scores and saliency maps.

    Result keys: input_text, locations, year_scores, date_saliency,
    location_saliency.
    """
    res = get_resources()
    result = inference.attribute(
        text,
        forward=res.forward,
        params=res.params,
        alphabet=res.alphabet,
        vocab_char_size=res.vocab_char_size,
    )
    return result.build_json()


def restore(
    text: str,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    temperature: float = DEFAULT_TEMPERATURE,
    max_restoration_len: int = DEFAULT_UNK_MAX_LEN,
) -> dict:
    """Restore '?' (known-length) / '#' (unknown-length) gaps in `text`.

    Result keys: input_text, top_prediction, predictions, prediction_saliency.
    """
    res = get_resources()
    result = inference.restore(
        text,
        forward=res.forward,
        params=res.params,
        alphabet=res.alphabet,
        vocab_char_size=res.vocab_char_size,
        beam_width=beam_width,
        temperature=temperature,
        unk_restoration_max_len=max_restoration_len,
    )
    return result.build_json()


_SEQ_BUCKETS = (64, 128, 256, 384, 512, 768)


@lru_cache(maxsize=None)
def _compiled_apply(seq_bucket, max_batch):
    """jit-compile one forward shape (fixed batch and sequence length)."""
    res = get_resources()

    @jax.jit
    def apply(params, fixed_text_char):
        return res.forward(
            params,
            text_char=fixed_text_char,
            text_char_onehot=None,
            vision_img=None,
            vision_available=None,
        )

    return apply


def _make_bucketed_forward(max_batch, seq_bucket):
    """Wrap a forward call so inputs are padded to a fixed batch/seq shape.

    The Aeneas model derives its attention mask from `text_char > 0` and only
    pools over real tokens, so zero-padding extra rows/columns does not change
    logits for the real rows. `beam_search_batch` slices logits to the current
    beam text length, which remains correct because columns keep their order.
    """

    def padded_forward(params, text_char=None, text_char_onehot=None,
                       vision_img=None, vision_available=None):
        if text_char_onehot is not None or vision_img is not None:
            raise ValueError("bucketed forward supports text_char input only")
        batch, length = text_char.shape
        if length > seq_bucket or batch > max_batch:
            raise ValueError(
                f"batch={batch}, length={length} exceed bucket "
                f"({max_batch}, {seq_bucket})"
            )
        fixed = jnp.zeros((max_batch, seq_bucket), dtype=text_char.dtype)
        fixed = fixed.at[:batch, :length].set(text_char)
        return _compiled_apply(seq_bucket, max_batch)(params, fixed)

    return padded_forward


def restore_fast(
    text: str,
    beam_width: int = 1,
    temperature: float = DEFAULT_TEMPERATURE,
    max_restoration_len: int = 20,
    a_penalty: float = 1.0,
) -> dict:
    """Same search as `inference.restore` but WITHOUT saliency maps.

    Saliency maps need extra JAX gradient passes for every predicted
    character, which dominated CPU time in our timing probe and is not
    needed for CER evaluation. This function copies only the non-saliency
    part of `inference.restore` (lines 401-457 of eval/inference.py) and
    calls the same official helpers. Returned keys match restore() minus
    `prediction_saliency`: input_text, top_prediction, predictions.
    """
    res = get_resources()
    if "?" not in text and "#" not in text:
        raise ValueError("At least one character must be missing.")

    count_unk = text.count(inference.ALPHABET_MISSING_UNK_RESTORE)
    (cleaned, _, text_padded, _, text_len, _, restore_mask_idx) = (
        inference._prepare_text(text, res.alphabet)
    )

    if inference.ALPHABET_MISSING_UNK_RESTORE in cleaned:
        if max_restoration_len < 1 or max_restoration_len > inference.UNK_RESTORATION_MAX_LEN:
            raise ValueError(
                f"max_restoration_len must be in 1..{inference.UNK_RESTORATION_MAX_LEN}"
            )
        max_len = min(
            text_len[0] - count_unk + max_restoration_len, inference.TEXT_LEN
        )
    else:
        max_len = text_len[0]

    # Efficiency only: _prepare_text pads to 768 with alphabet.pad ('#').
    # The model's attention mask ignores padding and has no fixed-length
    # positional embeddings; beam_search_batch immediately rstrips these pads
    # anyway. Stripping them here makes the first forward pass shorter.
    text_padded = text_padded.rstrip(res.alphabet.pad)

    # Pad every forward call to a fixed (batch, sequence) bucket so XLA
    # compiles each shape once instead of recompiling whenever the beam text
    # grows by one character or a new inscription length appears. Padding
    # rows/tokens are masked out by the model, so real logits are unchanged.
    seq_bucket = next(b for b in _SEQ_BUCKETS if b >= max_len)
    beam_result = eval_util.beam_search_batch(
        _make_bucketed_forward(beam_width, seq_bucket),
        res.params,
        res.alphabet,
        text_padded,
        restore_mask_idx,
        max_len=max_len,
        beam_width=beam_width,
        temperature=temperature,
        sequential_decoding=False,
        a_penalty=a_penalty,
    )
    predictions = [
        {
            "text": entry.text_pred[1:].rstrip(res.alphabet.pad),
            "restored": [i - 1 for i in entry.mask_idx],
            "score": math.exp(entry.pred_logprob),
        }
        for entry in beam_result
    ]
    return {
        "input_text": cleaned,
        "top_prediction": predictions[0]["text"] if predictions else "",
        "predictions": predictions,
    }


def attribute_scores(text: str) -> dict:
    """Same predictions as attribute() but without saliency maps.

    Runs exactly one forward pass (no jax.grad) and returns input_text,
    locations and year_scores in the same format as inference.attribute().
    """
    res = get_resources()
    (cleaned, _, text_padded, _, _, _, _) = inference._prepare_text(
        text, res.alphabet
    )
    text_padded = text_padded.rstrip(res.alphabet.pad)
    seq_bucket = next(b for b in _SEQ_BUCKETS if b >= len(text_padded))
    token_ids = [res.alphabet.char2idx[c] for c in text_padded]
    fixed = jnp.zeros((1, seq_bucket), dtype=jnp.int32)
    fixed = fixed.at[0, :len(token_ids)].set(jnp.array(token_ids, dtype=jnp.int32))
    date_logits, subregion_logits, _, _, _ = _compiled_apply(seq_bucket, 1)(
        res.params, fixed
    )
    location_probs = eval_util.softmax(np.asarray(subregion_logits)[0]).tolist()
    locations = sorted(
        ({"location_id": i, "score": p} for i, p in enumerate(location_probs)),
        key=lambda item: item["score"], reverse=True,
    )
    date_probs = eval_util.softmax(np.asarray(date_logits)[0]).tolist()
    return {
        "input_text": cleaned,
        "locations": locations,
        "year_scores": date_probs,
    }


def find_parallels(
    text: str,
    top_k: int = 20,
    include_test: bool = True,
    exclude_id: int | None = None,
) -> dict:
    """Return the most similar inscriptions from the LED dataset.

    Result keys: ids, ids_alt, text, location_ids, date_min, date_max,
    partner_link, score (each a list of `top_k` entries).

    `include_test=True` uses all embeddings, matching the official example;
    False restricts candidates to the training pool (`retrieval['emb_k']`).
    `exclude_id` is the dataset's integer `id` to remove from candidates
    (inference._get_relevant_texts already supports this; contextualize()
    does not forward it, so the loop below mirrors contextualize lines
    516-561 with exclude_id passed through).
    """
    res = get_resources()
    if exclude_id is None:
        result = inference.contextualize(
            text,
            res.dataset,
            res.retrieval,
            res.forward,
            res.params,
            res.alphabet,
            res.region_map,
            include_test=include_test,
            top_k=top_k,
        )
        return result.build_json()

    text_emb = inference._generate_text_emb(
        res.params, res.forward, res.alphabet, text, emb_mode="avg"
    )
    context_data, context_score = inference._get_relevant_texts(
        res.dataset,
        res.retrieval,
        text_emb,
        exclude_id=exclude_id,
        normalize=True,
        include_test=include_test,
        retrieval_top_k=top_k,
    )
    output = {
        "ids": [], "ids_alt": [], "text": [], "location_ids": [],
        "date_min": [], "date_max": [], "partner_link": [], "score": [],
    }
    for d, s in zip(context_data, context_score):
        output["ids"].append(d.get("record_number", d.get("id")))
        output["ids_alt"].append({k: str(v) for k, v in d["ids_alt"].items()})
        output["text"].append(d["text"])
        output["score"].append(float(s))
        if d.get("region_sub") is not None:
            name = region_names.region_name_filter(d["region_sub"])
            output["location_ids"].append(res.region_map["names_inv"][name])
        else:
            output["location_ids"].append(None)
        output["date_min"].append(
            int(d["date_min"]) if d.get("date_min") is not None else None)
        output["date_max"].append(
            int(d["date_max"]) if d.get("date_max") is not None else None)
        output["partner_link"].append(d.get("partner_link"))
    return output


def retrieve_ids(
    text: str,
    top_k: int = 20,
    include_test: bool = False,
    exclude_id: int | None = None,
) -> list[dict]:
    """Retrieval only: return [{'id': dataset_id, 'score': cosine_sim}].

    Unlike find_parallels(), this returns the integer dataset `id` (needed to
    join predictions with led.json metadata for evaluation). `include_test`
    defaults to False here, i.e. the training pool `retrieval['emb_k']`.
    `exclude_id` removes the query's own dataset id if it happens to be in the
    searched pool.
    """
    res = get_resources()
    text_emb = inference._generate_text_emb(
        res.params, res.forward, res.alphabet, text, emb_mode="avg"
    )
    context_data, context_score = inference._get_relevant_texts(
        res.dataset,
        res.retrieval,
        text_emb,
        exclude_id=exclude_id,
        normalize=True,
        include_test=include_test,
        retrieval_top_k=top_k,
    )
    return [
        {"id": int(d["id"]), "score": float(s)}
        for d, s in zip(context_data, context_score)
    ]
