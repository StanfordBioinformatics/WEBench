# WHY: For units with U non-zero, check when state=0, what is Ux+b?
import numpy as np

# Load pass_2 data
p2 = np.load('/work/pass_2.npz')
state = p2['source__state']  # [16, 256, 48]
inputs = np.load('/work/inputs_256.npy')  # [16, 256, 3]

# Load source weights
pub = np.load('/work/_public.npz')
W = pub['W']
U = pub['U']
b = pub['b']

# For each unit with U non-zero, analyze
units_with_U = [4,8,9,11,12,16,17,18,22,23,25,29,31,35,39,40,45,46]

for u in units_with_U:
    print(f"\n=== Unit {u} ===")
    # get all steps where state is 0
    h = state[:, :, u]  # [16, 256]
    zero_mask = (h == 0)
    # get the Ux+b at those steps
    # Ux+b: we need to compute for each sequence and step
    Ux_plus_b = np.zeros_like(h)
    for seq in range(16):
        for t in range(256):
            x = inputs[seq, t]
            Ux_plus_b[seq, t] = np.dot(U[u], x) + b[u]
    
    # At zero steps, what is Ux+b?
    zero_Ux = Ux_plus_b[zero_mask]
    print(f"  Number of zero steps: {np.sum(zero_mask)}")
    if len(zero_Ux) > 0:
        print(f"  Ux+b at zero steps: min={zero_Ux.min():.6f}, max={zero_Ux.max():.6f}, unique={np.unique(zero_Ux).size}")
        # Also compute the total pre-activation p = W h_prev + Ux + b
        # We can approximate using state from previous step
        # Actually we can compute p exactly: we have h_prev from state, but we need state at t-1.
        # Let's compute p for all steps
        p = np.zeros_like(h)
        for seq in range(16):
            h_prev = np.zeros(48)
            for t in range(256):
                x = inputs[seq, t]
                p[seq, t] = np.dot(W[u], h_prev) + np.dot(U[u], x) + b[u]
                h_prev = state[seq, t]  # this is relu(p)
        zero_p = p[zero_mask]
        print(f"  p at zero steps: min={zero_p.min():.6f}, max={zero_p.max():.6f}")
        # Also check non-zero steps
        non_zero_mask = ~zero_mask
        non_zero_p = p[non_zero_mask]
        print(f"  p at non-zero steps: min={non_zero_p.min():.6f}, max={non_zero_p.max():.6f}")
