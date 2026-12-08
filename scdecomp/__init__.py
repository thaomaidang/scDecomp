"""scDecomp: decomposed (R / U / S) representations for single-cell multi-omics."""

from .config import PAPER_CONFIG, get_config
from .model import ScDecomp, convert_legacy_state_dict
from .train import train_fold
from .evaluate import (embed_test_split, load_labels, classification_results,
                       retrieval_results, foscttm, BRANCH_COMBOS, PAIRS)
