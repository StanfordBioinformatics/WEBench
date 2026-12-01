"""lowrank_adult_relu: rank-r replacement of W2 in a UCI-Adult 108-64-64-2 ReLU MLP (plan 5.1, tabular arm)."""
from ._lowrank_common import Config, make_cell

CFG = Config(
    cell="lowrank_adult_relu", domain="tabular", variant="standard",
    summary="Replace W2 (64x64) of a trained UCI-Adult ReLU MLP by a low-rank product + bias; W1/W3 frozen",
    dataset="adult", act="relu", d_in=108, h=64, k=2, r=2, tv_gate_rel=1.4,
    agr_gate=0.98, acc_gate_pp=-1.0, teacher_epochs=10, teacher_train="distill",
    distill_schedule=((6, 1e-3), (2, 1e-4)),
)
globals().update(make_cell(CFG))
