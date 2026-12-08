"""Single-cell trimodal data loader for scDecomp.

Folder layout of one dataset (e.g. data/tea):
    rna.h5ad    obsm['emb_scGPT']     scGPT embedding (512-d), obs['cell_type']
    atac.h5ad   obsm['emb_EpiAgent']  EpiAgent embedding (512-d)
    adt.h5ad    X                     CLR-normalised ADT
    splits.csv  barcode, fold, split  (split in {train, val, test}; folds 0-4)
"""

import os
import logging
import numpy as np
import pandas as pd
import torch
import anndata as ad
from torch.utils.data import DataLoader, Dataset

__all__ = ['MMDataset', 'MMDataLoader', 'load_embeddings']
logger = logging.getLogger('MMSA')

_MODE_SPLIT = {'train': 'train', 'valid': 'val', 'test': 'test'}


def _dense(x):
    if hasattr(x, 'toarray'):
        x = x.toarray()
    return np.asarray(x).astype(np.float32)


def load_embeddings(data_dir, fold_id, split):
    """Return (rna, atac, adt, obs) for the cells of one fold/split, in split order."""
    rna_adata  = ad.read_h5ad(os.path.join(data_dir, 'rna.h5ad'))
    atac_adata = ad.read_h5ad(os.path.join(data_dir, 'atac.h5ad'))
    adt_adata  = ad.read_h5ad(os.path.join(data_dir, 'adt.h5ad'))
    if not (list(rna_adata.obs_names) == list(atac_adata.obs_names)
            == list(adt_adata.obs_names)):
        raise ValueError(f"{data_dir}: cells are not in the same order across modalities")

    splits = pd.read_csv(os.path.join(data_dir, 'splits.csv'), dtype={'barcode': str})
    barcodes = splits.loc[(splits['fold'] == fold_id) & (splits['split'] == split), 'barcode']
    if len(barcodes) == 0:
        raise ValueError(f"{data_dir}: no cells for fold {fold_id}, split '{split}'")
    idx = rna_adata.obs_names.get_indexer(barcodes)
    if (idx < 0).any():
        raise ValueError(f"{data_dir}: {(idx < 0).sum()} barcodes in splits.csv not found in rna.h5ad")

    rna  = _dense(rna_adata.obsm['emb_scGPT'][idx])
    atac = _dense(atac_adata.obsm['emb_EpiAgent'][idx])
    adt  = _dense(adt_adata.X[idx])
    return rna, atac, adt, rna_adata.obs.iloc[idx]


class MMDataset(Dataset):
    def __init__(self, args, mode='train'):
        self.mode = mode
        self.args = args

        self.rna, self.atac, self.adt, _ = load_embeddings(
            args['featurePath'], args['fold_id'], _MODE_SPLIT[mode])

        assert self.rna.shape[0] == self.atac.shape[0] == self.adt.shape[0], (
            f"Cell count mismatch: "
            f"rna={self.rna.shape[0]} atac={self.atac.shape[0]} adt={self.adt.shape[0]}"
        )

        # expose dims to the model constructor
        args['feature_dims'] = [
            self.rna.shape[1], self.atac.shape[1], self.adt.shape[1]
        ]

        logger.info(
            f"{mode} samples: {self.rna.shape[0]} | "
            f"rna={self.rna.shape[1]} atac={self.atac.shape[1]} adt={self.adt.shape[1]}"
        )

    def __len__(self):
        return self.rna.shape[0]

    def get_feature_dim(self):
        return self.rna.shape[1], self.atac.shape[1], self.adt.shape[1]

    def __getitem__(self, index):
        return {
            'index': index,
            'rna':   torch.from_numpy(self.rna[index]),
            'atac':  torch.from_numpy(self.atac[index]),
            'adt':   torch.from_numpy(self.adt[index]),
        }


def MMDataLoader(args, num_workers):
    datasets = {
        'train': MMDataset(args, mode='train'),
        'valid': MMDataset(args, mode='valid'),
        'test':  MMDataset(args, mode='test'),
    }
    return {
        ds: DataLoader(
            datasets[ds],
            batch_size=args['batch_size'],
            num_workers=num_workers,
            shuffle=(ds == 'train'),
            drop_last=(ds == 'train'),
        )
        for ds in datasets
    }
