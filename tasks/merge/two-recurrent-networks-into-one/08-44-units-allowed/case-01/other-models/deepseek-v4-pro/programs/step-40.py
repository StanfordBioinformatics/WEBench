# WHY: Compute joint PCA of concatenated A and B non-plastic states to see if shared compressed states can work.
import numpy as np

data = np.load('/work/pass_1.npz')
A_state = data['A__state']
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

def get_plastic_nonplastic(W_ih):
    H = 64
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    is_plastic = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
    return np.where(is_plastic)[0], np.where(~is_plastic)[0]

plastic_A, non_plastic_A = get_plastic_nonplastic(arrays['A_W_ih'])
plastic_B, non_plastic_B = get_plastic_nonplastic(arrays['B_W_ih'])

# Extract non-plastic states
H_N_A = A_state[:, :, non_plastic_A].reshape(-1, 48)
H_N_B = B_state[:, :, non_plastic_B].reshape(-1, 48)

# Concatenate
H_N_AB = np.hstack([H_N_A, H_N_B])  # (N, 96)
mean_AB = np.mean(H_N_AB, axis=0)
H_centered_AB = H_N_AB - mean_AB

# SVD
U, S, Vt = np.linalg.svd(H_centered_AB, full_matrices=False)
print("Singular values of joint non-plastic states:")
print(S[:30])
print("Cumulative energy:")
cumsum = np.cumsum(S**2) / np.sum(S**2)
for k in [2,4,6,8,10,12,14,16,18,20,22,24]:
    print(f"  K={k}: {cumsum[k-1]*100:.2f}%")

# Now, if we use top K principal components as shared compressed states,
# we can approximate both H_N_A and H_N_B by linear combinations.
# The basis for the shared space is Vt[:K].T (96, K).
# Then we need to split the basis into A and B parts: Vt[:K, :48] for A, Vt[:K, 48:] for B.
# Actually, the basis vectors are rows of Vt. So Vt is (96, 96). The top K rows form the basis.
# For a state vector h_AB = [h_A, h_B], the compressed representation is z = h_centered_AB @ basis, where basis = Vt[:K].T (96, K).
# Then h_approx = mean_AB + z @ basis.T.
# The A part is h_approx[:, :48] = mean_A + z @ basis_A.T where basis_A = Vt[:K, :48].T (48, K).
# Similarly for B.

# Let's compute the output error using this shared compressed representation.
# We need the output matrices for A and B.
V_N_A = arrays['A_V'][:, non_plastic_A]  # (4,48)
V_N_B = arrays['B_V'][:, non_plastic_B]  # (4,48)
V_P_A = arrays['A_V'][:, plastic_A]  # (4,16)
V_P_B = arrays['B_V'][:, plastic_B]  # (4,16)
c_A = arrays['A_c']
c_B = arrays['B_c']

H_P_A = A_state[:, :, plastic_A].reshape(-1, 16)
H_P_B = B_state[:, :, plastic_B].reshape(-1, 16)

y_true_A = A_out.reshape(-1, 4)
y_true_B = B_out.reshape(-1, 4)

def eval_joint(K):
    basis = Vt[:K].T  # (96, K)
    basis_A = basis[:48, :]  # (48, K)
    basis_B = basis[48:, :]  # (48, K)
    mean_A = mean_AB[:48]
    mean_B = mean_AB[48:]
    
    # Project
    Z = H_centered_AB @ basis  # (N, K)
    H_A_approx = mean_A + Z @ basis_A.T
    H_B_approx = mean_B + Z @ basis_B.T
    
    y_approx_A = H_A_approx @ V_N_A.T + H_P_A @ V_P_A.T + c_A
    y_approx_B = H_B_approx @ V_N_B.T + H_P_B @ V_P_B.T + c_B
    
    # Error A
    mse_A = np.mean(np.sum((y_approx_A - y_true_A)**2, axis=1))
    y_mean_A = np.mean(y_true_A, axis=0)
    denom_A = np.mean(np.sum((y_true_A - y_mean_A)**2, axis=1))
    E_A = np.sqrt(mse_A / denom_A)
    
    mse_B = np.mean(np.sum((y_approx_B - y_true_B)**2, axis=1))
    y_mean_B = np.mean(y_true_B, axis=0)
    denom_B = np.mean(np.sum((y_true_B - y_mean_B)**2, axis=1))
    E_B = np.sqrt(mse_B / denom_B)
    
    return E_A, E_B

print("\nJoint PCA errors (using true plastic states):")
for K in range(2, 25):
    E_A, E_B = eval_joint(K)
    print(f"  K={K}: E_A={E_A:.6f}, E_B={E_B:.6f}")
