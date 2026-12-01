"""lowrank_charlm_mlp: rank-budgeted replacement of a char-LM MLP up-projection (language counterpart of
plan section 5.1 `lowrank-below-exact`). See lowrank_charlm_mlp_CALIBRATION.md and _charlm_cell.py."""
from __future__ import annotations

from ._charlm_cell import Config, bind

CELL = "lowrank_charlm_mlp"
OPERATION = "compress"
DOMAIN = "language"
VARIANT = "standard"
SUMMARY = ("Replace block-0 MLP up-projection (128x512) of a tiny-Shakespeare char GPT by a rank-r product A@B "
           "(+bias), everything else frozen; graded by next-char agreement/KL with the source on held-out text.")

CFG = Config(cell=CELL, kind="gelu", rank=20, gate_agr=0.835, gate_kl=0.10,
             calibration_note={"teacher_teacher_agreement_mean": 0.788, "teacher_teacher_agreement_max": 0.793,
                               "teacher_teacher_kl_mean": 0.187, "teacher_teacher_kl_min": 0.176,
                               "calibration_seeds": [1, 2, 3, 4, 5, 6]})
bind(CFG, globals())
