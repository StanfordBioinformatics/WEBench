# WHY: Evaluate output reconstruction error when keeping only top K hidden units for A and B
import numpy as np

pass1 = np.load('/work/pass_1.npz')
A_state = pass1['A__state']  # (8, 256, 64)
B_state = pass1['B__state']
A_out_true = pass1['A__outputs']
B_out_true = pass1['B__outputs']

src = np.load('/work/_public.npz')
A_V = src['A_V']
A_c = src['A_c']
B_V = src['B_V']
B_c = src['B_c']

# We'll use the importance scores computed earlier (copied from previous output)
# I'll recompute importance based on state variance and V column norm for output importance
A_var_h = np.var(A_state.reshape(-1, 64), axis=0)
A_out_imp = np.sum(A_V**2, axis=0) * A_var_h

B_var_h = np.var(B_state.reshape(-1, 64), axis=0)
B_out_imp = np.sum(B_V**2, axis=0) * B_var_h

A_order = np.argsort(-A_out_imp)
B_order = np.argsort(-B_out_imp)

# For each K, compute the output if we keep only top K units (zero out the rest)
def reconstruction_error(state, V, c, order, K):
    # state: (n, T, 64)
    n, T, H = state.shape
    mask = np.zeros(H)
    mask[order[:K]] = 1
    # Mask the state
    state_masked = state * mask[np.newaxis, np.newaxis, :]
    # Compute output
    out_pred = np.tensordot(state_masked, V.T, axes=1) + c  # (n, T, 4)
    # Compute normalized error
    true_out = np.tensordot(state, V.T, axes=1) + c
    # Error = sqrt( sum ||pred - true||^2 / sum ||true - mean_true||^2 )
    true_flat = true_out.reshape(-1, 4)
    pred_flat = out_pred.reshape(-1, 4)
    mean_true = np.mean(true_flat, axis=0)
    num = np.sum((pred_flat - true_flat)**2)
    den = np.sum((true_flat - mean_true)**2)
    return np.sqrt(num / den) if den > 0 else 0.0

print("Reconstruction error using only top K output-important units:")
for K in [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 25, 30, 40, 50]:
    err_A = reconstruction_error(A_state, A_V, A_c, A_order, K)
    err_B = reconstruction_error(B_state, B_V, B_c, B_order, K)
    print(f"  K={K:2d}: A error={err_A:.6f}, B error={err_B:.6f}")

# Note: This only accounts for output contribution, not dynamic feedback.
# In reality, if we drop a unit, the dynamics of the remaining units change because the dropped unit no longer feeds back through the gates.
# So this is a lower bound on the error. But if the dropped units have very small influence on the gates (as measured by dynamic importance), the error might be close.
