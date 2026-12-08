# scDecomp

Code for *Decomposed Representations Mitigate the Alignment–Specificity Trade-off in Multi-Omics* (NeurIPS 2026).

```
scdecomp/
  config.py     hyperparameters used for all paper runs (TEA-seq and DOGMA-seq)
  model.py      R / U / S backbone (+ checkpoint loader)
  trainer.py    pretraining loop, Eq. 6
  data.py       loads scGPT / EpiAgent / ADT embeddings from .h5ad
  train.py      train_fold(): train one CV fold
  evaluate.py   linear probe (classification) and FOSCTTM (retrieval)
data/           embeddings + CV splits for TEA-seq and DOGMA-seq
checkpoints/    pretrained checkpoints, {tea,dogma}/fold_1
reproduce_scDecomp.ipynb   reproduces Table 1 (classification) and Table 2 (FOSCTTM)
```

## Setup
```bash
pip install -r requirements.txt
```

## Data
`data/` contains the pre-extracted embeddings (scGPT for RNA, EpiAgent for ATAC, CLR-normalised ADT)
and the 5-fold cross-validation splits:
```
data/{tea,dogma}/
  rna.h5ad    : obsm['emb_scGPT'], obs['cell_type']
  atac.h5ad   : obsm['emb_EpiAgent']
  adt.h5ad    : X
  splits.csv  : barcode, fold, split (train / val / test)
```

## Reproduce
Open `reproduce_scDecomp.ipynb` from this folder and run all.
`TRAIN = True` trains all 5 folds from scratch (into `runs/`) and reports mean ± std over folds. `TRAIN = False` runs a quick check with the pretrained checkpoints on fold 1.

Train a single fold from Python:
```python
from scdecomp import train_fold
train_fold('data/tea', fold_id=0, ckpt_dir='runs/tea/fold_0')
```

## Contact
For questions about the code or paper, or if you would like to connect, feel free to email Thao M. Dang at [thaomaidang@gmail.com](mailto:thaomaidang@gmail.com).

## Citation
```bibtex
@inproceedings{
dang2026decomposed,
title={Decomposed Representations Mitigate the Alignment{\textendash}Specificity Trade-off in Multi-Omics},
author={Thao M. Dang and Feng Jiang and Hehuan Ma and Yuzhi Guo and Jingquan Yan and Haiqing Li and Saiyang Na and Zheng Zheng and Thuc Anh Tran and Jean Gao and Junzhou Huang},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
url={https://openreview.net/forum?id=tY6lfTLggZ}
}
```
