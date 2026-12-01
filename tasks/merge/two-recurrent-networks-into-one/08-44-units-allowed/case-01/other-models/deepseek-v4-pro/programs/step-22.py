# WHY: Compute influence of each unit on plastic units' gates and output for both A and B.
import numpy as np

# Load arrays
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

def analyze_influence(name, W_ih, W_hh, V):
    # Identify plastic units: non-zero rows in W_ih for r gate (0:64) or z gate (64:128)
    # Actually, we saw plastic units have non-zero rows in both r and z. Let's define plastic as those with any non-zero in r row.
    W_ir = W_ih[:64]
    W_iz = W_ih[64:128]
    is_plastic = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
    plastic_units = np.where(is_plastic)[0]
    non_plastic_units = np.where(~is_plastic)[0]
    print(f"\n=== {name} ===")
    print(f"Plastic units ({len(plastic_units)}): {plastic_units}")
    print(f"Non-plastic units ({len(non_plastic_units)}): {non_plastic_units}")
    
    W_hr = W_hh[:64]
    W_hz = W_hh[64:128]
    W_hn = W_hh[128:192]
    
    # For each unit j, compute influence on plastic units
    inf_r = np.sum(np.abs(W_hr[plastic_units, :][:, j] for j in range(64)?) Wait, easier:
    inf_r = np.sum(np.abs(W_hr[plastic_units, :]), axis=0)  # shape (64,): sum over plastic rows of absolute weights from unit j
    inf_z = np.sum(np.abs(W_hz[plastic_units, :]), axis=0)
    inf_n = np.sum(np.abs(W_hn[plastic_units, :]), axis=0)
    V_norm = np.linalg.norm(V, axis=0)
    
    # Total influence on plastic gates
    total_inf_gates = inf_r + inf_z + inf_n
    # Output contribution (we need variance, but we can use V_norm as proxy)
    # Combine into a score
    print("Top 10 non-plastic units by total influence on plastic gates:")
    idx_np = np.argsort(total_inf_gates[non_plastic_units])[::-1]
    for rank, idx in enumerate(idx_np[:10]):
        unit = non_plastic_units[idx]
        print(f"  unit {unit}: inf_r={inf_r[unit]:.2f}, inf_z={inf_z[unit]:.2f}, inf_n={inf_n[unit]:.2f}, total={total_inf_gates[unit]:.2f}, V_norm={V_norm[unit]:.2f}")
    print("Bottom 10 non-plastic units by total influence on plastic gates:")
    for rank, idx in enumerate(idx_np[-10:]):
        unit = non_plastic_units[idx]
        print(f"  unit {unit}: inf_r={inf_r[unit]:.2f}, inf_z={inf_z[unit]:.2f}, inf_n={inf_n[unit]:.2f}, total={total_inf_gates[unit]:.2f}, V_norm={V_norm[unit]:.2f}")
    
    # Also compute the influence of plastic units on each other (to consider dropping some plastic)
    inf_r_plastic = np.sum(np.abs(W_hr[plastic_units, :][:, plastic_units]), axis=0)  # shape (len(plastic),): influence of plastic unit j on other plastic units
    print("Plastic units influence on plastic gates (total):")
    for i, unit in enumerate(plastic_units):
        inf_total = inf_r_plastic[i] + np.sum(np.abs(W_hz[plastic_units, :][:, unit])) + np.sum(np.abs(W_hn[plastic_units, :][:, unit]))
        print(f"  unit {unit}: V_norm={V_norm[unit]:.2f}, inf_on_plastic={inf_total:.2f}")
    
    return plastic_units, non_plastic_units, inf_r, inf_z, inf_n, V_norm

plastic_A, non_plastic_A, inf_r_A, inf_z_A, inf_n_A, V_norm_A = analyze_influence(
    "A", arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_V'])
plastic_B, non_plastic_B, inf_r_B, inf_z_B, inf_n_B, V_norm_B = analyze_influence(
    "B", arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_V'])
