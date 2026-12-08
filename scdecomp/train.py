"""Train scDecomp on one cross-validation fold."""

import gc
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch

from .config import get_config
from .data import MMDataLoader
from .model import ScDecomp
from .trainer import Trainer

logger = logging.getLogger('MMSA')


def setup_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _set_logger(log_file, verbose=True):
    logger.setLevel(logging.DEBUG)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] - %(message)s'))
    logger.addHandler(fh)
    if verbose:
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(ch)


def train_fold(data_dir, fold_id, ckpt_dir, device='cuda:0', verbose=True, **overrides):
    """Train one fold and return the path of the best checkpoint.

    data_dir: dataset folder (rna/atac/adt.h5ad + splits.csv), e.g. data/tea
    The best model (lowest validation loss) is saved to
    ckpt_dir/tripid_sc_best.pth.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:2")
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    _set_logger(Path(ckpt_dir) / 'train.log', verbose)

    args = get_config(**overrides)
    args.featurePath = data_dir
    args.fold_id     = fold_id
    args.ckpt_dir    = ckpt_dir
    args.device      = torch.device(device if torch.cuda.is_available() else 'cpu')
    logger.info(f"[scDecomp] fold {fold_id} | data={data_dir} | ckpt={ckpt_dir} | {dict(args)}")

    setup_seed(args.seed)
    dataloader = MMDataLoader(args, args.num_workers)
    model      = ScDecomp(args).to(args.device)
    trainer    = Trainer(args)
    trainer.do_train([model], dataloader)

    best_ckpt = os.path.join(ckpt_dir, 'tripid_sc_best.pth')
    del model
    torch.cuda.empty_cache()
    gc.collect()
    return best_ckpt
