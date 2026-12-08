"""
scDecomp backbone (R / U / S decomposition) — with architecture ablation support.

args.syn_type     : 'bilinear' (default) | 'mlp' | 'concat' | 'addition'
args.use_residual : True (default) | False

Modality convention:
  r / RNA  — scGPT embeddings
  a / ATAC — EpiAgent embeddings
  d / ADT  — raw normalised protein counts
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Synergy modules ───────────────────────────────────────────────────────────

class BilinearSynergy(nn.Module):
    """Original: LayerNorm(out(relu((W_a x_a) ⊙ (W_b x_b))))
    Second-order interaction — cannot be decomposed into single-modality terms.
    """
    def __init__(self, d):
        super().__init__()
        self.proj_a = nn.Linear(d, d)
        self.proj_b = nn.Linear(d, d)
        self.out    = nn.Linear(d, d)
        self.norm   = nn.LayerNorm(d)

    def forward(self, x_a, x_b):
        h = self.proj_a(x_a) * self.proj_b(x_b)
        h = F.relu(h, inplace=True)
        return self.norm(self.out(h))


class ConcatSynergy(nn.Module):
    """Ablation: concat(x_a, x_b) → MLP → LayerNorm.
    Gives the network full access to both modalities but only linear combinations.
    Strongest naive baseline — tests whether multiplicative interaction is needed.
    """
    def __init__(self, d):
        super().__init__()
        self.mlp  = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.ReLU(inplace=True),
            nn.Linear(d, d),
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, x_a, x_b):
        return self.norm(self.mlp(torch.cat([x_a, x_b], dim=-1)))


class AdditionSynergy(nn.Module):
    """Ablation: (x_a + x_b) → MLP → LayerNorm.
    Symmetric linear fusion — standard residual-style combination.
    Weaker baseline: each input can in principle be recovered from the sum.
    """
    def __init__(self, d):
        super().__init__()
        self.mlp  = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(inplace=True),
            nn.Linear(d, d),
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, x_a, x_b):
        return self.norm(self.mlp(x_a + x_b))


class MLPSynergy(nn.Module):
    """Ablation: MLP applied to x_a only, ignoring x_b (single-modality upper bound).
    Useful to check how much the second modality contributes at all.
    """
    def __init__(self, d):
        super().__init__()
        self.mlp  = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(inplace=True),
            nn.Linear(d, d),
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, x_a, x_b):
        # processes only x_a — deliberately ignores x_b
        return self.norm(self.mlp(x_a))


_SYN_REGISTRY = {
    'bilinear': BilinearSynergy,
    'concat':   ConcatSynergy,
    'addition': AdditionSynergy,
    'mlp':      MLPSynergy,
}


# ── scDecomp backbone ───────────────────────────────────────────────────────────

class ScDecomp(nn.Module):
    def __init__(self, args):
        super().__init__()

        self.orig_d_r, self.orig_d_a, self.orig_d_d = args.feature_dims

        self.d = args.latent_dim
        d = self.d

        self.output_dropout = getattr(args, 'output_dropout', 0.1)

        # architecture ablation flags
        self.syn_type     = getattr(args, 'syn_type',     'bilinear')
        self.use_residual = getattr(args, 'use_residual', True)

        assert self.syn_type in _SYN_REGISTRY, \
            f"Unknown syn_type '{self.syn_type}'. Choose from {list(_SYN_REGISTRY)}"

        r = max(d // 4, 1)
        self.rank_r = r

        # shallow input projections
        self.proj_r = nn.Identity() if self.orig_d_r == d else nn.Linear(self.orig_d_r, d, bias=False)
        self.proj_a = nn.Identity() if self.orig_d_a == d else nn.Linear(self.orig_d_a, d, bias=False)
        self.proj_d = nn.Identity() if self.orig_d_d == d else nn.Linear(self.orig_d_d, d, bias=False)

        # R branch: shared low-rank encoder
        self.encoder_c_down = nn.Linear(d, r, bias=False)
        self.encoder_c_up   = nn.Linear(r, d, bias=False)

        # U branch: sparse per-modality encoders
        self.encoder_s_r = nn.Linear(d, d, bias=False)
        self.encoder_s_a = nn.Linear(d, d, bias=False)
        self.encoder_s_d = nn.Linear(d, d, bias=False)

        self.u_refine_r = self._build_mlp(d)
        self.u_refine_a = self._build_mlp(d)
        self.u_refine_d = self._build_mlp(d)
        self.u_norm_r   = nn.LayerNorm(d)
        self.u_norm_a   = nn.LayerNorm(d)
        self.u_norm_d   = nn.LayerNorm(d)

        # S branch: selected synergy module
        # ra = RNA×ATAC,  rd = RNA×ADT,  da = ADT×ATAC
        SynModule    = _SYN_REGISTRY[self.syn_type]
        self.syn_ra  = SynModule(d)
        self.syn_rd  = SynModule(d)
        self.syn_da  = SynModule(d)

        # cross-prediction heads
        self.pred_d_from_ra = self._build_mlp(d)   # predict ADT  from (RNA, ATAC)
        self.pred_a_from_rd = self._build_mlp(d)   # predict ATAC from (RNA, ADT)
        self.pred_r_from_da = self._build_mlp(d)   # predict RNA  from (ADT, ATAC)

        # decoders
        self.decoder_r = nn.Linear(d * 3, d, bias=False)
        self.decoder_a = nn.Linear(d * 3, d, bias=False)
        self.decoder_d = nn.Linear(d * 3, d, bias=False)

    def _build_mlp(self, d):
        return nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(inplace=True),
            nn.Dropout(self.output_dropout),
            nn.Linear(d, d),
        )

    @staticmethod
    def _squeeze_seq(x):
        if x.dim() == 3:
            if x.size(1) == 1: return x.squeeze(1)
            if x.size(2) == 1: return x.squeeze(2)
            raise ValueError(f"ScDecomp: bad shape {tuple(x.shape)}")
        return x

    def u_sparse_l1(self):
        return (
            self.encoder_s_r.weight.abs().mean() +
            self.encoder_s_a.weight.abs().mean() +
            self.encoder_s_d.weight.abs().mean()
        ) / 3.0

    def forward(self, rna, atac, adt):
        x_r = self._squeeze_seq(rna)
        x_a = self._squeeze_seq(atac)
        x_d = self._squeeze_seq(adt)

        proj_x_r = self.proj_r(x_r)
        proj_x_a = self.proj_a(x_a)
        proj_x_d = self.proj_d(x_d)

        # ── R branch: shared low-rank redundancy ─────────────────────────────
        c_r_sim = self.encoder_c_up(self.encoder_c_down(proj_x_r))
        c_a_sim = self.encoder_c_up(self.encoder_c_down(proj_x_a))
        c_d_sim = self.encoder_c_up(self.encoder_c_down(proj_x_d))

        # ── U branch: per-modality uniqueness ────────────────────────────────
        if self.use_residual:
            u_r_in = proj_x_r - c_r_sim
            u_a_in = proj_x_a - c_a_sim
            u_d_in = proj_x_d - c_d_sim
        else:
            u_r_in, u_a_in, u_d_in = proj_x_r, proj_x_a, proj_x_d

        u_r_raw  = self.encoder_s_r(u_r_in)
        u_a_raw  = self.encoder_s_a(u_a_in)
        u_d_raw  = self.encoder_s_d(u_d_in)

        last_h_r = self.u_norm_r(self.u_refine_r(u_r_raw) + u_r_raw)
        last_h_a = self.u_norm_a(self.u_refine_a(u_a_raw) + u_a_raw)
        last_h_d = self.u_norm_d(self.u_refine_d(u_d_raw) + u_d_raw)

        # ── S branch: pairwise synergy ────────────────────────────────────────
        z_syn_ra = self.syn_ra(last_h_r, last_h_a)   # RNA × ATAC
        z_syn_rd = self.syn_rd(last_h_r, last_h_d)   # RNA × ADT
        z_syn_da = self.syn_da(last_h_d, last_h_a)   # ADT × ATAC

        pred_d_from_ra = self.pred_d_from_ra(z_syn_ra)
        pred_a_from_rd = self.pred_a_from_rd(z_syn_rd)
        pred_r_from_da = self.pred_r_from_da(z_syn_da)

        # each modality's synergy context = mean of the two pairs it appears in
        x_syn_for_r = (z_syn_ra + z_syn_rd) / 2.0
        x_syn_for_a = (z_syn_ra + z_syn_da) / 2.0
        x_syn_for_d = (z_syn_rd + z_syn_da) / 2.0

        # ── Reconstruction ────────────────────────────────────────────────────
        recon_r = self.decoder_r(torch.cat([last_h_r, c_r_sim, x_syn_for_r], dim=-1))
        recon_a = self.decoder_a(torch.cat([last_h_a, c_a_sim, x_syn_for_a], dim=-1))
        recon_d = self.decoder_d(torch.cat([last_h_d, c_d_sim, x_syn_for_d], dim=-1))

        return {
            # R branch
            'c_r_sim': c_r_sim, 'c_a_sim': c_a_sim, 'c_d_sim': c_d_sim,
            # U branch
            'last_h_r': last_h_r, 'last_h_a': last_h_a, 'last_h_d': last_h_d,
            # S branch
            'z_syn_ra': z_syn_ra, 'z_syn_rd': z_syn_rd, 'z_syn_da': z_syn_da,
            # cross-predictions
            'pred_d_from_ra': pred_d_from_ra,
            'pred_a_from_rd': pred_a_from_rd,
            'pred_r_from_da': pred_r_from_da,
            # reconstruction targets
            'origin_r': proj_x_r, 'origin_a': proj_x_a, 'origin_d': proj_x_d,
            # reconstructions
            'recon_r':  recon_r,  'recon_a':  recon_a,  'recon_d':  recon_d,
        }


TriPID_SC = ScDecomp   # name used in the original training scripts


# ── checkpoint compatibility ─────────────────────────────────────────────────
# The released checkpoints were saved with the original variable names
# (l = RNA, a = ATAC, v = ADT). Map them onto the names used here
# (r = RNA, a = ATAC, d = ADT). Pure renaming — the weights are untouched.
_LEGACY_RENAMES = [
    ('pred_v_from_la.', 'pred_d_from_ra.'),
    ('pred_a_from_lv.', 'pred_a_from_rd.'),
    ('pred_l_from_va.', 'pred_r_from_da.'),
    ('syn_la.', 'syn_ra.'), ('syn_lv.', 'syn_rd.'), ('syn_va.', 'syn_da.'),
    ('proj_l.', 'proj_r.'), ('proj_v.', 'proj_d.'),
    ('encoder_s_l.', 'encoder_s_r.'), ('encoder_s_v.', 'encoder_s_d.'),
    ('u_refine_l.', 'u_refine_r.'), ('u_refine_v.', 'u_refine_d.'),
    ('u_norm_l.', 'u_norm_r.'), ('u_norm_v.', 'u_norm_d.'),
    ('decoder_l.', 'decoder_r.'), ('decoder_v.', 'decoder_d.'),
]


def convert_legacy_state_dict(state):
    if isinstance(state, dict):
        for key in ('backbone_state_dict', 'model_state_dict'):
            if key in state:
                state = state[key]
                break
    out = {}
    for k, v in state.items():
        for old, new in _LEGACY_RENAMES:
            if k.startswith(old):
                k = new + k[len(old):]
                break
        out[k] = v
    return out
