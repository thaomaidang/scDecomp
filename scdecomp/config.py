"""Hyperparameters used for every scDecomp run reported in the paper.

These are the *effective* values the paper checkpoints were trained with.
They are identical for TEA-seq and DOGMA-seq (no dataset-specific tuning).
"""

class Config(dict):
    """dict with attribute access (args.batch_size == args['batch_size'])."""
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)

    __setattr__ = dict.__setitem__


PAPER_CONFIG = {
    # ── architecture ────────────────────────────────────────────────────────
    'latent_dim':     50,          # d  (R bottleneck rank r = d // 4 = 12)
    'output_dropout': 0.5,         # dropout inside the 2-layer MLPs
    'syn_type':       'bilinear',  # 'bilinear' | 'concat' | 'addition' | 'mlp'
    'use_residual':   True,        # U sees (x - r) instead of x

    # ── loss weights (Eq. 6) ────────────────────────────────────────────────
    'syn_weight':   1.0,           # lambda_S
    'recon_weight': 0.1,           # lambda_rec
    'l1_weight':    1e-4,          # lambda_U
    'nuc_weight':   0.0,           # optional nuclear norm on R (unused in paper)
    'temperature':  0.07,          # InfoNCE temperature tau
    'ablation':     'full',        # 'full' | 'no_clip' | 'no_syn' | 'no_recon' | 'no_l1'

    # ── optimisation ────────────────────────────────────────────────────────
    'batch_size':    16,           # also the number of InfoNCE negatives
    'update_epochs': 10,           # gradient accumulation steps
    'learning_rate': 1e-4,         # Adam
    'grad_clip':     0.6,          # clip_grad_value_ (-1 disables)
    'patience':      5,            # ReduceLROnPlateau patience (factor 0.5)
    'early_stop':    10,           # epochs without val improvement before stopping
    'num_workers':   4,
    'seed':          1245,
    'save_every_epoch': False,     # True keeps tripid_sc_epochXXX.pth files
}


def get_config(**overrides):
    cfg = dict(PAPER_CONFIG)
    unknown = set(overrides) - set(cfg) - {'feature_dims', 'device', 'ckpt_dir'}
    if unknown:
        raise KeyError(f"Unknown config keys: {sorted(unknown)}")
    cfg.update(overrides)
    return Config(cfg)
