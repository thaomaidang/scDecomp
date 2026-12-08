"""Evaluation used for the paper tables.

Cell-type classification (Tables 1 & 3)
    Branch embeddings of the held-out TEST cells of each fold are split 50/50
    (stratified, random_state=42). A sklearn LogisticRegression
    (max_iter=2000, default L2) is trained on one half and scored on the other.
    Branch features are concatenated over modalities:
        R = [r_RNA ; r_ATAC ; r_ADT]
        U = [u_RNA ; u_ATAC ; u_ADT]
        S = [s_(RNA,ATAC) ; s_(RNA,ADT) ; s_(ATAC,ADT)]   (the three pairwise synergies)
    and combinations (e.g. U+S) are concatenations of those blocks.

Cross-modal retrieval (Tables 2 & 4)
    FOSCTTM on the TEST cells between the per-modality embeddings of a branch,
    using cosine distance, averaged over both retrieval directions.
    For S, the per-modality embedding is s^(m) = mean of the two pairwise
    synergies involving m (Section 4.4).
"""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .config import get_config
from .data import load_embeddings
from .model import ScDecomp, convert_legacy_state_dict

MODALITIES     = ('rna', 'atac', 'adt')
PAIRS          = [('rna', 'atac'), ('rna', 'adt'), ('atac', 'adt')]
BRANCH_COMBOS  = ['R', 'U', 'S', 'R+U', 'R+S', 'U+S', 'R+U+S']
PROBE_SEED     = 42
LOGREG_KW      = dict(max_iter=2000, solver='lbfgs', n_jobs=-1)


# ── model / embeddings ───────────────────────────────────────────────────────
def load_model(ckpt_path, feature_dims, device='cuda:0', **overrides):
    args = get_config(**overrides)
    args.feature_dims = list(feature_dims)
    model = ScDecomp(args).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(convert_legacy_state_dict(state))
    model.eval()
    return model


@torch.no_grad()
def extract_branches(model, rna, atac, adt, device='cuda:0', batch_size=256):
    keys = ['c_r_sim', 'c_a_sim', 'c_d_sim', 'last_h_r', 'last_h_a', 'last_h_d',
            'z_syn_ra', 'z_syn_rd', 'z_syn_da']
    buf = {k: [] for k in keys}
    for i in range(0, rna.shape[0], batch_size):
        out = model(torch.from_numpy(rna[i:i + batch_size]).to(device),
                    torch.from_numpy(atac[i:i + batch_size]).to(device),
                    torch.from_numpy(adt[i:i + batch_size]).to(device))
        for k in keys:
            buf[k].append(out[k].cpu())
    o = {k: torch.cat(v).numpy() for k, v in buf.items()}
    return {
        'R': {'rna': o['c_r_sim'], 'atac': o['c_a_sim'], 'adt': o['c_d_sim']},
        'U': {'rna': o['last_h_r'], 'atac': o['last_h_a'], 'adt': o['last_h_d']},
        # per-modality synergy context s^(m) (used for retrieval)
        'S': {'rna':  (o['z_syn_ra'] + o['z_syn_rd']) / 2.0,
              'atac': (o['z_syn_ra'] + o['z_syn_da']) / 2.0,
              'adt':  (o['z_syn_rd'] + o['z_syn_da']) / 2.0},
        # pairwise synergies (used for classification)
        'S_pairs': {'rna_atac': o['z_syn_ra'], 'rna_adt': o['z_syn_rd'],
                    'atac_adt': o['z_syn_da']},
    }


def embed_test_split(data_dir, fold_id, ckpt_path, device='cuda:0'):
    rna, atac, adt, obs = load_embeddings(data_dir, fold_id, 'test')
    model = load_model(ckpt_path, [rna.shape[1], atac.shape[1], adt.shape[1]], device)
    embs  = extract_branches(model, rna, atac, adt, device)
    del model
    torch.cuda.empty_cache()
    return embs, obs


# ── labels ───────────────────────────────────────────────────────────────────
def load_labels(obs, label_key='cell_type'):
    """Cell-type labels from rna.obs[label_key]."""
    return obs[label_key].astype(str).to_numpy()


# ── classification ───────────────────────────────────────────────────────────
def branch_features(embs):
    blocks = {
        'R': np.concatenate([embs['R'][m] for m in MODALITIES], 1),
        'U': np.concatenate([embs['U'][m] for m in MODALITIES], 1),
        'S': np.concatenate([embs['S_pairs'][p] for p in ('rna_atac', 'rna_adt', 'atac_adt')], 1),
    }
    return {c: np.concatenate([blocks[b] for b in c.split('+')], 1) for c in BRANCH_COMBOS}


def linear_probe(X, labels, seed=PROBE_SEED):
    y = LabelEncoder().fit_transform(labels)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=seed, stratify=y)
    pred = LogisticRegression(**LOGREG_KW).fit(Xtr, ytr).predict(Xte)
    return {
        'Acc': float(accuracy_score(yte, pred)),
        'wF1': float(f1_score(yte, pred, average='weighted', zero_division=0)),
        'mF1': float(f1_score(yte, pred, average='macro',    zero_division=0)),
    }


def classification_results(embs, labels, combos=BRANCH_COMBOS):
    feats = branch_features(embs)
    return {c: linear_probe(feats[c], labels) for c in combos}


# ── retrieval ────────────────────────────────────────────────────────────────
def _l2norm(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def foscttm(x, y):
    """Fraction Of Samples Closer Than the True Match (cosine distance, both directions)."""
    x = _l2norm(x.astype(np.float32))
    y = _l2norm(y.astype(np.float32))
    n = x.shape[0]
    dist = 1.0 - x @ y.T
    diag = np.diag(dist)
    closer_xy = (dist < diag[:, None]).sum(axis=1) / (n - 1)
    closer_yx = (dist < diag[None, :]).sum(axis=0) / (n - 1)
    return float((closer_xy.mean() + closer_yx.mean()) / 2.0)


def retrieval_results(embs, branches=('R', 'U', 'S')):
    return {b: {f'{a}-{c}': foscttm(embs[b][a], embs[b][c]) for a, c in PAIRS}
            for b in branches}
