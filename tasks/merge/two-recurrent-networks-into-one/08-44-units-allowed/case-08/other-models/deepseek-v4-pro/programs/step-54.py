# WHY: Evaluate pass_8 (cand_22_22) errors
import numpy as np

pass8 = np.load('/work/pass_8.npz')
pass1 = np.load('/work/pass_1.npz')

cand_out = pass8['cand_22_22__outputs']  # (8,256,8)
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
print(f"cand_22_22 E_A = {err_A:.6f}, E_B = {err_B:.6f}")

# Final quarter
def quarter_error(pred, true, start=192, end=256):
    pred_q = pred[:, start:end, :]
    true_q = true[:, start:end, :]
    return compute_error(pred_q, true_q)

print(f"F_A = {quarter_error(cand_out[:,:,0:4], A_out):.6f}")
print(f"F_B = {quarter_error(cand_out[:,:,4:8], B_out):.6f}")
