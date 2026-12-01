"""lowrank_fmnist_relu: rank-6 replacement of W2 in a Fashion-MNIST 784-128-128-10 ReLU MLP (plan 5.1)."""
from ._lowrank_common import Config, make_cell

CFG = Config(
    cell="lowrank_fmnist_relu", domain="vision", variant="standard",
    summary="Replace W2 (128x128) of a trained Fashion-MNIST ReLU MLP by a rank-6 product + bias; W1/W3 frozen",
    dataset="fmnist", act="relu", d_in=784, h=128, k=10, r=6,
    agr_gate=0.935, acc_gate_pp=-2.0, teacher_epochs=6, distill_schedule=((2, 1e-3),),
)
globals().update(make_cell(CFG))
