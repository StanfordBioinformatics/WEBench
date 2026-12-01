# WHY: Evaluate error of PCA-projected merged GRU (pass_5)
import numpy as np

pass5 = np.load('/work/pass_5.npz')
pass1 = np.load('/work/pass_1.npz')

cand_out = pass5['answer__outputs']  # (8, 256, 8)
A_out = pass1['A__outputs']
B_out = pass1['B__outputs']

def compute_error(pred, true):
    true_flat = true.reshape(-1, true.shape[-1])
    pred_flat = pred.reshape(-1, pred.shape[-1])
    mean_true = np.mean(true_flat, axis=0)
    num = np.sum((pred_flat - true_flat)**2)
    den = np.sum((true_flat - mean_true)**2)
    return np.sqrt(num / den) if den > 0 else 0.0

err_A = compute_error(cand_out[:,:,0:4], A_out)
err_B = compute_error(cand_out[:,:,4:8], B_out)
print(f"PCA merged E_A = {err_A:.6f}")
print(f"PCA merged E_B = {err_B:.6f}")

# Per sequence
def per_seq_error(pred, true):
    n = true.shape[0]
    true_flat = true.reshape(-1, true.shape[-1])
    mean_true = np.mean(true_flat, axis=0)
    errors = []
    for i in range(n):
        num = np.sum((pred[i] - true[i])**2)
        den = np.sum((true[i] - mean_true)**2)
        errors.append(np.sqrt(num/den) if den>0 else 0)
    return np.array(errors)

errs_A = per_seq_error(cand_out[:,:,0:4], A_out)
errs_B = per_seq_error(cand_out[:,:,4:8], B_out)
print("A per-seq:", errs_A)
print("B per-seq:", errs_B)
