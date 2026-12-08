"""scDecomp pretraining trainer (Eq. 6: L_R + l_S L_S + l_rec L_rec + l_U L_U).

Loss ablations (args.ablation):
  'full' | 'no_clip' | 'no_syn' | 'no_recon' | 'no_l1'

Lambda weights (all overridable via config dict):
  recon_weight : default 0.1   (λ_rec)
  l1_weight    : default 1e-4  (λ_U)
  syn_weight   : default 1.0   (λ_S)
  nuc_weight   : default 0.0   (optional nuclear norm on R)

Batch dict keys expected from the DataLoader:
  'rna'  : scGPT embeddings
  'atac' : EpiAgent embeddings
  'adt'  : raw normalised protein counts
"""

import os
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

logger = logging.getLogger('MMSA')


def _clip_loss(c_r, c_d, c_a, temperature=0.07):
    c_r = F.normalize(c_r, dim=-1)
    c_d = F.normalize(c_d, dim=-1)
    c_a = F.normalize(c_a, dim=-1)
    batch  = c_r.size(0)
    labels = torch.arange(batch, device=c_r.device)

    def nce(a, b):
        logits = torch.matmul(a, b.T) / temperature
        return (F.cross_entropy(logits, labels) +
                F.cross_entropy(logits.T, labels)) / 2.0

    return (nce(c_r, c_d) + nce(c_r, c_a) + nce(c_d, c_a)) / 3.0


class MSE(nn.Module):
    def forward(self, pred, real):
        return ((real - pred) ** 2).mean()


def _r_nuclear_norm(backbone):
    W = backbone.encoder_c_up.weight @ backbone.encoder_c_down.weight
    return torch.linalg.svdvals(W).sum()


class Trainer():
    def __init__(self, args):
        self.args     = args
        self.MSE      = MSE()
        self.ckpt_dir = getattr(args, 'ckpt_dir', './pt_sc')
        os.makedirs(self.ckpt_dir, exist_ok=True)

        self.recon_weight = getattr(args, 'recon_weight', 0.1)
        self.l1_weight    = getattr(args, 'l1_weight',    1e-4)
        self.syn_weight   = getattr(args, 'syn_weight',   1.0)
        self.nuc_weight   = getattr(args, 'nuc_weight',   0.0)
        self.ablation     = getattr(args, 'ablation',     'full')
        self.temperature  = getattr(args, 'temperature',  0.07)
        self.save_every_epoch = getattr(args, 'save_every_epoch', False)

        logger.info(
            f"[TriPID] ablation={self.ablation}  "
            f"syn_w={self.syn_weight}  recon_w={self.recon_weight}  "
            f"l1_w={self.l1_weight}"
        )

    def _forward_losses(self, model, batch_data):
        backbone = model[0]
        rna  = batch_data['rna'].to(self.args.device)
        atac = batch_data['atac'].to(self.args.device)
        adt  = batch_data['adt'].to(self.args.device)
        out  = backbone(rna, atac, adt)
        zero = torch.zeros((), device=self.args.device)

        # L_R — contrastive alignment across modalities
        loss_clip = zero if self.ablation == 'no_clip' else \
            _clip_loss(out['c_r_sim'], out['c_d_sim'], out['c_a_sim'], self.temperature)

        # L_S — cross-modal synergy prediction
        if self.ablation == 'no_syn':
            loss_syn_pred = loss_syn_ra_d = loss_syn_rd_a = loss_syn_da_r = zero
        else:
            loss_syn_ra_d = self.MSE(out['pred_d_from_ra'], out['origin_d'])
            loss_syn_rd_a = self.MSE(out['pred_a_from_rd'], out['origin_a'])
            loss_syn_da_r = self.MSE(out['pred_r_from_da'], out['origin_r'])
            loss_syn_pred = loss_syn_ra_d + loss_syn_rd_a + loss_syn_da_r

        # L_rec — modality reconstruction
        loss_recon = zero if self.ablation == 'no_recon' else (
            self.MSE(out['recon_r'], out['origin_r']) +
            self.MSE(out['recon_a'], out['origin_a']) +
            self.MSE(out['recon_d'], out['origin_d'])
        )

        # L_U — sparsity on uniqueness encoders
        loss_u_l1 = zero if self.ablation == 'no_l1' else backbone.u_sparse_l1()

        # nuclear norm on R (optional)
        loss_r_nuc = _r_nuclear_norm(backbone) if self.nuc_weight > 0 else zero

        total = (
            loss_clip
            + self.syn_weight   * loss_syn_pred
            + self.recon_weight * loss_recon
            + self.l1_weight    * loss_u_l1
            + self.nuc_weight   * loss_r_nuc
        )

        parts = {
            'clip':       loss_clip.item(),
            'syn_pred':   loss_syn_pred.item(),
            'syn_ra_d':   loss_syn_ra_d.item() if self.ablation != 'no_syn' else 0.0,
            'syn_rd_a':   loss_syn_rd_a.item() if self.ablation != 'no_syn' else 0.0,
            'syn_da_r':   loss_syn_da_r.item() if self.ablation != 'no_syn' else 0.0,
            'recon':      loss_recon.item(),
            'u_l1':       loss_u_l1.item(),
            'r_nuc':      loss_r_nuc.item(),
        }
        return total, parts

    def do_train(self, model, dataloader, return_epoch_results=False):
        assert len(model) >= 1
        params    = list(model[0].parameters())
        optimizer = optim.Adam(params, lr=self.args.learning_rate)
        scheduler = ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=self.args.patience,
        )
        early_stop_patience = getattr(self.args, 'early_stop', 10)
        best_val, best_epoch, epochs = float('inf'), 0, 0
        epoch_results = {'train': [], 'valid': [], 'test': []} if return_epoch_results else None
        parts_keys = ['clip', 'syn_pred', 'syn_ra_d', 'syn_rd_a', 'syn_da_r', 'recon', 'u_l1', 'r_nuc']

        while True:
            epochs += 1
            model[0].train()
            running, n_batches = 0.0, 0
            running_p = {k: 0.0 for k in parts_keys}
            left = self.args.update_epochs

            with tqdm(dataloader['train'], desc=f"[{self.ablation}] Epoch {epochs}",
                      leave=False, mininterval=10) as td:
                for batch_data in td:
                    if left == self.args.update_epochs:
                        optimizer.zero_grad()
                    left -= 1
                    total, parts = self._forward_losses(model, batch_data)
                    total.backward()
                    if self.args.grad_clip != -1.0:
                        nn.utils.clip_grad_value_(model[0].parameters(), self.args.grad_clip)
                    running += total.item()
                    for k, v in parts.items():
                        running_p[k] += v
                    n_batches += 1
                    if not left:
                        optimizer.step()
                        left = self.args.update_epochs
                if not left:
                    optimizer.step()

            train_loss = running / max(n_batches, 1)
            parts_str  = " ".join(f"{k}={v/max(n_batches,1):.4f}" for k, v in running_p.items())
            logger.info(f">> [{self.ablation}] Epoch {epochs} TRAIN >> loss={train_loss:.4f} {parts_str}")

            val_loss  = self.do_test(model, dataloader['valid'], mode='VAL')
            test_loss = self.do_test(model, dataloader['test'],  mode='TEST')
            scheduler.step(val_loss)

            if self.save_every_epoch:
                torch.save({
                    'epoch': epochs,
                    'backbone_state_dict': model[0].state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss, 'val_loss': val_loss, 'test_loss': test_loss,
                    'ablation': self.ablation,
                }, os.path.join(self.ckpt_dir, f"tripid_sc_epoch{epochs:03d}.pth"))

            if val_loss < best_val - 1e-6:
                best_val, best_epoch = val_loss, epochs
                best_path = os.path.join(self.ckpt_dir, "tripid_sc_best.pth")
                torch.save(model[0].state_dict(), best_path)
                logger.info(f"★ [{self.ablation}] New best val {best_val:.4f} @ epoch {epochs}")

            if return_epoch_results:
                epoch_results['train'].append({'Loss': train_loss})
                epoch_results['valid'].append({'Loss': val_loss})
                epoch_results['test'].append({'Loss': test_loss})

            if epochs - best_epoch >= early_stop_patience:
                logger.info(f"Early stop [{self.ablation}] @ epoch {epochs}")
                return epoch_results if return_epoch_results else None

    def do_test(self, model, dataloader, mode='VAL', return_sample_results=False):
        model[0].eval()
        parts_keys = ['clip', 'syn_pred', 'syn_ra_d', 'syn_rd_a', 'syn_da_r', 'recon', 'u_l1', 'r_nuc']
        running, n_batches = 0.0, 0
        running_p = {k: 0.0 for k in parts_keys}
        with torch.no_grad():
            with tqdm(dataloader, desc=mode, leave=False, mininterval=10) as td:
                for batch_data in td:
                    total, parts = self._forward_losses(model, batch_data)
                    running += total.item()
                    for k, v in parts.items():
                        running_p[k] += v
                    n_batches += 1
        eval_loss = running / max(n_batches, 1)
        parts_str = " ".join(f"{k}={v/max(n_batches,1):.4f}" for k, v in running_p.items())
        logger.info(f"{mode} [{self.ablation}] >> loss={eval_loss:.4f} {parts_str}")
        return eval_loss
