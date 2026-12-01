# WHY: Analyze plastic unit importance for A and B to potentially drop some and increase compressed units.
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

def get_plastic_nonplastic(W_ih):
    H = 64
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    is_plastic = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
    return np.where(is_plastic)[0], np.where(~is_plastic)[0]

def analyze_plastic(name, W_ih, W_hh, b_ih, b_hh, V, state_data):
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    P = len(plastic)
    H = 64
    
    # Output contribution
    V_P = V[:, plastic]  # (4, P)
    V_norm = np.linalg.norm(V_P, axis=0)  # (P,)
    
    # State variance
    H_P = state_data[:, :, plastic].reshape(-1, P)
    var_P = np.var(H_P, axis=0)
    direct_contrib = V_norm**2 * var_P
    
    # Outgoing influence on other plastic units
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:3*H]
    
    W_hr_PP = W_hr[plastic][:, plastic]
    W_hz_PP = W_hz[plastic][:, plastic]
    W_hn_PP = W_hn[plastic][:, plastic]
    
    # For each plastic unit j, sum of absolute outgoing weights to other plastic units
    out_hr = np.sum(np.abs(W_hr_PP), axis=0) - np.abs(np.diag(W_hr_PP))
    out_hz = np.sum(np.abs(W_hz_PP), axis=0) - np.abs(np.diag(W_hz_PP))
    out_hn = np.sum(np.abs(W_hn_PP), axis=0) - np.abs(np.diag(W_hn_PP))
    out_tot = out_hr + out_hz + out_hn
    
    # Incoming influence from other plastic units
    in_hr = np.sum(np.abs(W_hr_PP), axis=1) - np.abs(np.diag(W_hr_PP))
    in_hz = np.sum(np.abs(W_hz_PP), axis=1) - np.abs(np.diag(W_hz_PP))
    in_hn = np.sum(np.abs(W_hn_PP), axis=1) - np.abs(np.diag(W_hn_PP))
    in_tot = in_hr + in_hz + in_hn
    
    print(f"\n=== {name} Plastic Units ===")
    print(f"Indices: {plastic}")
    print(f"{'Unit':>4} {'V_norm':>8} {'var':>8} {'contrib':>10} {'out_tot':>8} {'in_tot':>8}")
    idx_sorted = np.argsort(direct_contrib)[::-1]
    for i in idx_sorted:
        unit = plastic[i]
        print(f"{unit:4d} {V_norm[i]:8.4f} {var_P[i]:8.6f} {direct_contrib[i]:10.6f} {out_tot[i]:8.2f} {in_tot[i]:8.2f}")
    
    return plastic, direct_contrib, out_tot, in_tot, V_norm, var_P

data = np.load('/work/pass_1.npz')
A_state = data['A__state']
B_state = data['B__state']

plastic_A, contrib_A, out_A, in_A, V_norm_A, var_A = analyze_plastic(
    "A", arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'], A_state)
plastic_B, contrib_B, out_B, in_B, V_norm_B, var_B = analyze_plastic(
    "B", arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], arrays['B_V'], B_state)
