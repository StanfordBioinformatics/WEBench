# WHY: Compute bounds on the n-gate pre-activations for A and B to see if they are in the linear regime of tanh.
import numpy as np

arrays = {}
for prefix in ['A_', 'B_']:
    for suffix in ['W_ih', 'W_hh', 'b_ih', 'b_hh', 'V', 'c']:
        name = prefix + suffix
        try:
            arr = eval(name)
            arrays[name] = arr
        except NameError:
            pass
if not arrays:
    from __main__ import W
    for k, v in W.items():
        arrays[k] = v

def bound_n_gate(name, W_ih, W_hh, b_ih, b_hh):
    W_in = W_ih[128:192]  # 64x8
    W_hn = W_hh[128:192]  # 64x64
    b_in = b_ih[128:192]
    b_hn = b_hh[128:192]
    r = 1 / (1 + np.exp(-(b_ih[:64] + b_hh[:64])))  # constant for non-plastic, but we use worst-case 1 for plastic? Actually r is at most 1.
    # But for bound we can use r=1 worst-case.
    # For each unit i:
    abs_W_in_sum = np.sum(np.abs(W_in), axis=1)
    abs_W_hn_sum = np.sum(np.abs(W_hn), axis=1)
    max_pre = abs_W_in_sum + np.abs(b_in) + 1.0 * (abs_W_hn_sum + np.abs(b_hn))  # r <= 1
    print(f"\n=== {name} n-gate pre-activation max bound ===")
    print(f"  Min: {max_pre.min():.4f}, Max: {max_pre.max():.4f}, Mean: {max_pre.mean():.4f}")
    # How many have max < 1? (where tanh is quite linear)
    print(f"  Number with max bound < 1: {np.sum(max_pre < 1)}")
    print(f"  Number with max bound < 2: {np.sum(max_pre < 2)}")
    print(f"  Number with max bound < 5: {np.sum(max_pre < 5)}")
    # Also compute the "typical" bound assuming h is not extreme? Not allowed.
    return max_pre

max_pre_A = bound_n_gate("A", arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'])
max_pre_B = bound_n_gate("B", arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'])

# Also compute the same for r and z gates: max pre-activation
def bound_gate(name, W_ih, W_hh, b_ih, b_hh, gate_idx):
    # gate_idx: 0 for r, 1 for z
    start = gate_idx * 64
    W_i = W_ih[start:start+64]
    W_h = W_hh[start:start+64]
    b_i = b_ih[start:start+64]
    b_h = b_hh[start:start+64]
    abs_W_i_sum = np.sum(np.abs(W_i), axis=1)
    abs_W_h_sum = np.sum(np.abs(W_h), axis=1)
    max_pre = abs_W_i_sum + np.abs(b_i) + abs_W_h_sum + np.abs(b_h)  # h in [-1,1]
    print(f"\n=== {name} gate {['r','z'][gate_idx]} pre-activation max bound ===")
    print(f"  Min: {max_pre.min():.4f}, Max: {max_pre.max():.4f}, Mean: {max_pre.mean():.4f}")
    return max_pre

bound_gate("A", arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], 0)
bound_gate("A", arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], 1)
bound_gate("B", arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], 0)
bound_gate("B", arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], 1)
