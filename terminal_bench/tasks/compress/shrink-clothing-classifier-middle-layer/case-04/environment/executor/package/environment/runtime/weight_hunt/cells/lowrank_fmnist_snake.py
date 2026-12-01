"""lowrank_fmnist_snake: rank-r replacement of W2 in a Fashion-MNIST 784-128-128-10 Snake MLP (plan 5.1, nonstandard)."""
from ._lowrank_common import Config, make_cell

CFG = Config(
    cell="lowrank_fmnist_snake", domain="vision", variant="nonstandard",
    summary="Replace W2 (128x128) of a trained Fashion-MNIST Snake MLP by a low-rank product + bias; W1/W3 frozen",
    dataset="fmnist", act="snake", d_in=784, h=128, k=10, r=8, tv_gate_rel=1.4,
    agr_gate=0.935, acc_gate_pp=-2.0, teacher_epochs=6, distill_schedule=((3, 1e-3), (2, 1e-4)),
)
globals().update(make_cell(CFG))
