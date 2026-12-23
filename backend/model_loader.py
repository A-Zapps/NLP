"""Load the Aeneas model, dataset and retrieval embeddings exactly once.

The loading sequence follows the official example script
(external/predictingthepast/inference_example.py, lines 63-100 and 121-164)
and the library helpers `inference.load_dataset` / `inference.load_retrieval`.
Nothing here is a guessed API: every call below is taken from that source.

`get_resources()` is wrapped in `functools.lru_cache(maxsize=1)`, so the
first call does the heavy work and every later call returns the same object.
"""

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import pickle

import jax

from predictingthepast.eval import inference
from predictingthepast.models.model import Model
from predictingthepast.util import alphabet as util_alphabet

# Project layout: <project>/backend/model_loader.py -> <project>/data/*.pkl
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("AENEAS_DATA_DIR", PROJECT_ROOT / "data"))

CHECKPOINT_PATH = DATA_DIR / "aeneas_117149994_2.pkl"
DATASET_PATH = DATA_DIR / "led.json"
RETRIEVAL_PATH = DATA_DIR / "led_emb_xid117149994.pkl"
LANGUAGE = "latin"


@dataclass
class AeneasResources:
    """Everything needed to call the Aeneas inference functions."""

    model_config: dict
    region_map: dict
    alphabet: object  # predictingthepast.util.alphabet.LatinAlphabet
    params: object  # JAX pytree of model weights
    forward: callable  # model.apply bound with the checkpoint config
    dataset: dict  # int id -> led.json record
    retrieval: dict  # processed embeddings from inference.load_retrieval

    @property
    def vocab_char_size(self) -> int:
        return self.model_config["vocab_char_size"]


def load_checkpoint(path, language):
    """Load the checkpoint pickle and rebuild the pieces used by inference.

    This mirrors inference_example.py::load_checkpoint. A checkpoint holds:
    model_config (constructor kwargs), params (weights), alphabet and
    region_map (region id <-> name mapping).
    """
    with open(path, "rb") as f:
        checkpoint = pickle.load(f)

    # Move the weights to the default JAX device once (CPU on this machine).
    params = jax.device_put(checkpoint["params"])

    # Rebuild the model with the training-time config and expose apply().
    model = Model(**checkpoint["model_config"])
    forward = model.apply

    region_map = checkpoint["region_map"]

    if language == "latin":
        alphabet = util_alphabet.LatinAlphabet()
    else:
        raise ValueError(f"Unsupported language for this project: {language}")

    return checkpoint["model_config"], region_map, alphabet, params, forward


@lru_cache(maxsize=1)
def get_resources() -> AeneasResources:
    """Load checkpoint, dataset and embeddings once and cache the bundle."""
    model_config, region_map, alphabet, params, forward = load_checkpoint(
        CHECKPOINT_PATH, LANGUAGE
    )
    dataset = inference.load_dataset(DATASET_PATH)
    retrieval = inference.load_retrieval(RETRIEVAL_PATH)
    return AeneasResources(
        model_config=model_config,
        region_map=region_map,
        alphabet=alphabet,
        params=params,
        forward=forward,
        dataset=dataset,
        retrieval=retrieval,
    )
