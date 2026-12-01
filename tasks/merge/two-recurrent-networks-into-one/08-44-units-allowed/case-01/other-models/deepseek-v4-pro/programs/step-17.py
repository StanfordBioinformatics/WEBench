# WHY: Analyze the constant gate values for non-plastic units in A and B.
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

def analyze_non_plastic(name, W_ih, W_hh, b_ih, b_hh, V):
    # Identify non-plastic units: those with zero rows in W_ih for r and z gates
    zero_r_ih = np.all(W_ih[:64] == 0, axis=1)  # 64 bool
    zero_z_ih = np.all(W_ih[64:128] == 0, axis=1)
    zero_r_hh = np.all(W_hh[:64] == 0, axis=1)
    zero_z_hh = np.all(W_hh[64:128] == 0, axis=1)
    
    # Non-plastic: both r and z input/recurrent are all zero? Actually, we saw exactly 48 units have both r and z zero rows. The plastic units have non-zero rows.
    # Let's identify by zero rows in W_ih (both r and z). But some units might have zero in W_ih but non-zero in W_hh? Check.
    is_non_plastic = zero_r_ih & zero_z_ih  # if both r and z have zero input rows
    non_plastic_units = np.where(is_non_plastic)[0]
    plastic_units = np.where(~is_non_plastic)[0]
    print(f"\n=== {name} ===")
    print(f"Non-plastic units ({len(non_plastic_units)}): {non_plastic_units}")
    print(f"Plastic units ({len(plastic_units)}): {plastic_units}")
    
    # For non-plastic units, compute r_t = sig(b_ir + b_hr) and z_t = sig(b_iz + b_hz)
    b_ir = b_ih[:64]
    b_iz = b_ih[64:128]
    b_hr = b_hh[:64]
    b_hz = b_hh[64:128]
    r_const = 1 / (1 + np.exp(-(b_ir + b_hr)))  # sigmoid
    z_const = 1 / (1 + np.exp(-(b_iz + b_hz)))
    
    print("Non-plastic unit constant gates:")
    for i in non_plastic_units:
        print(f"  unit {i}: r={r_const[i]:.4f}, z={z_const[i]:.4f}")
    
    # For plastic units, their r and z vary; but we can look at the biases to see their range
    print("Plastic unit biases (b_ir+b_hr, b_iz+b_hz):")
    for i in plastic_units:
        print(f"  unit {i}: r_bias={b_ir[i]+b_hr[i]:.4f}, z_bias={b_iz[i]+b_hz[i]:.4f}")
    
    # Also check if non-plastic units have non-zero W_hh rows? They have zero rows in W_hh too, as seen.
    # But they have non-zero n gate weights.
    
    return non_plastic_units, plastic_units, r_const, z_const

non_plastic_A, plastic_A, r_A, z_A = analyze_non_plastic("A", arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'])
non_plastic_B, plastic_B, r_B, z_B = analyze_non_plastic("B", arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], arrays['B_V'])

# Check overlap between plastic units of A and B
print(f"\nPlastic A: {plastic_A}")
print(f"Plastic B: {plastic_B}")
print(f"Intersection: {np.intersect1d(plastic_A, plastic_B)}")
