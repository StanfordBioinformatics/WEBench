# WHY: Compute pre-activations for zero input and zero state to see default gate values.
import numpy as np
A_W_ih = W['A_W_ih']
A_W_hh = W['A_W_hh']
A_b_ih = W['A_b_ih']
A_b_hh = W['A_b_hh']
B_W_ih = W['B_W_ih']
B_W_hh = W['B_W_hh']
B_b_ih = W['B_b_ih']
B_b_hh = W['B_b_hh']

def default_gate(b_ih_gate, b_hh_gate):
    # pre-activation = b_ih + b_hh (since x=0, h=0)
    pre = b_ih_gate + b_hh_gate
    # sigmoid
    gate = 1 / (1 + np.exp(-pre))
    return gate

for name, b_ih, b_hh in [('A_r', A_b_ih[:64], A_b_hh[:64]),
                          ('A_z', A_b_ih[64:128], A_b_hh[64:128]),
                          ('A_n', A_b_ih[128:], A_b_hh[128:]),
                          ('B_r', B_b_ih[:64], B_b_hh[:64]),
                          ('B_z', B_b_ih[64:128], B_b_hh[64:128]),
                          ('B_n', B_b_ih[128:], B_b_hh[128:])]:
    g = default_gate(b_ih, b_hh)
    print(f"{name}: default gate mean {g.mean():.3f}, min {g.min():.3f}, max {g.max():.3f}")
