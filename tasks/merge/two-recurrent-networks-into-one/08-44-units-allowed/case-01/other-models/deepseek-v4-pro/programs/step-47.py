# WHY: Analyze the gate pre-activations for plastic units to assess linear approximation quality.
import numpy as np

data = np.load('/work/pass_3.npz')
A_r = data['A__reset_gate']  # (8,256,64)
A_z = data['A__update_gate']
B_r = data['B__reset_gate']
B_z = data['B__update_gate']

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

def get_plastic(W_ih):
    H = 64
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    is_plastic = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
    return np.where(is_plastic)[0]

plastic_A = get_plastic(arrays['A_W_ih'])
plastic_B = get_plastic(arrays['B_W_ih'])

print("A plastic r gate stats (per unit):")
for i, unit in enumerate(plastic_A):
    vals = A_r[:, :, unit].ravel()
    print(f"  unit {unit}: min={vals.min():.4f}, max={vals.max():.4f}, mean={vals.mean():.4f}, std={vals.std():.4f}")

print("\nA plastic z gate stats:")
for i, unit in enumerate(plastic_A):
    vals = A_z[:, :, unit].ravel()
    print(f"  unit {unit}: min={vals.min():.4f}, max={vals.max():.4f}, mean={vals.mean():.4f}, std={vals.std():.4f}")

print("\nB plastic r gate stats:")
for i, unit in enumerate(plastic_B):
    vals = B_r[:, :, unit].ravel()
    print(f"  unit {unit}: min={vals.min():.4f}, max={vals.max():.4f}, mean={vals.mean():.4f}, std={vals.std():.4f}")

print("\nB plastic z gate stats:")
for i, unit in enumerate(plastic_B):
    vals = B_z[:, :, unit].ravel()
    print(f"  unit {unit}: min={vals.min():.4f}, max={vals.max():.4f}, mean={vals.mean():.4f}, std={vals.std():.4f}")
