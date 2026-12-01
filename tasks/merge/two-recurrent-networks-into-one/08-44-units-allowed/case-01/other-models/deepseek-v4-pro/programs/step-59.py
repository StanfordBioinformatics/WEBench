# WHY: Compute SVD of plastic states and outputs to assess compressibility of the plastic part.
import numpy as np

data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (8,256,64)
B_state = data['B__state']
A_out = data['A__outputs']
B_out = data['B__outputs']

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

H_P_A = A_state[:, :, plastic_A].reshape(-1, len(plastic_A))
H_P_B = B_state[:, :, plastic_B].reshape(-1, len(plastic_B))

U_A, s_A, Vt_A = np.linalg.svd(H_P_A, full_matrices=False)
U_B, s_B, Vt_B = np.linalg.svd(H_P_B, full_matrices=False)

print("A plastic state singular values:")
print(s_A)
cumsum_A = np.cumsum(s_A**2) / np.sum(s_A**2)
for k in range(1, 17):
    print(f"  K={k}: {cumsum_A[k-1]*100:.2f}%")

print("\nB plastic state singular values:")
print(s_B)
cumsum_B = np.cumsum(s_B**2) / np.sum(s_B**2)
for k in range(1, 17):
    print(f"  K={k}: {cumsum_B[k-1]*100:.2f}%")

# Also check SVD of the outputs directly?
print("\nA output singular values (over time):")
U_o, s_o, Vt_o = np.linalg.svd(A_out.reshape(-1, 4), full_matrices=False)
print(s_o)

print("\nB output singular values:")
U_o, s_o, Vt_o = np.linalg.svd(B_out.reshape(-1, 4), full_matrices=False)
print(s_o)

# Check correlation between A and B outputs?
print("\nCorrelation between A and B outputs (flattened):")
A_flat = A_out.reshape(-1, 4)
B_flat = B_out.reshape(-1, 4)
for i in range(4):
    for j in range(4):
        corr = np.corrcoef(A_flat[:, i], B_flat[:, j])[0,1]
        if abs(corr) > 0.1:
            print(f"  A[{i}] vs B[{j}]: {corr:.4f}")
