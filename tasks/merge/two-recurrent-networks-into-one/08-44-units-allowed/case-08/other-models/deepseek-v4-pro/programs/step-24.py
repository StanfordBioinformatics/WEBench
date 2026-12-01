# WHY: Compute error of candidate network compared to sources
import numpy as np

pass2 = np.load('/work/pass_2.npz')
pass1 = np.load('/work/pass_1.npz')

cand_out = pass2['answer__outputs']  # (8, 256, 8)
A_out = pass1['A__outputs']  # (8, 256, 4)
B_out = pass1['B__outputs']

# Compute normalized error per source
def compute_error(pred, true):
    # pred: (n, T, 4), true: (n, T, 4)
    n, T, k = true.shape
    true_flat = true.reshape(-1, k)
    pred_flat = pred.reshape(-1, k)
    mean_true = np.mean(true_flat, axis=0)
    num = np.sum((pred_flat - true_flat)**2)
    den = np.sum((true_flat - mean_true)**2)
    return np.sqrt(num / den) if den > 0 else 0.0

err_A = compute_error(cand_out[:, :, 0:4], A_out)
err_B = compute_error(cand_out[:, :, 4:8], B_out)
print(f"E_A = {err_A:.6f}")
print(f"E_B = {err_B:.6f}")

# Also compute per-sequence errors to see variance
def per_seq_error(pred, true):
    n, T, k = true.shape
    true_flat = true.reshape(-1, k)
    mean_true = np.mean(true_flat, axis=0)
    errors = []
    for i in range(n):
        num = np.sum((pred[i] - true[i])**2)
        den = np.sum((true[i] - mean_true)**2)
        errors.append(np.sqrt(num/den) if den>0 else 0)
    return np.array(errors)

errs_A = per_seq_error(cand_out[:,:,0:4], A_out)
errs_B = per_seq_error(cand_out[:,:,4:8], B_out)
print("A per-sequence errors:", errs_A)
print("B per-sequence errors:", errs_B)
print("Mean A:", np.mean(errs_A), "Std A:", np.std(errs_A))
print("Mean B:", np.mean(errs_B), "Std B:", np.std(errs_B))
