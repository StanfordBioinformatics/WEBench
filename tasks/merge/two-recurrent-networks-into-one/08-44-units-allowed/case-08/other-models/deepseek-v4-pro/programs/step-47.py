# WHY: Analyze per-step error of v1 candidate to see if error grows over time.
import numpy as np

pass6 = np.load('/work/pass_6.npz')
pass1 = np.load('/work/pass_1.npz')

cand_out = pass6['answer__outputs']  # (8, 256, 8)
A_out = pass1['A__outputs']  # (8, 256, 4)
B_out = pass1['B__outputs']

# Compute squared error per step, averaged over batch
diff_A = cand_out[:,:,0:4] - A_out
diff_B = cand_out[:,:,4:8] - B_out

mse_A_t = np.mean(np.sum(diff_A**2, axis=2), axis=0)  # (256,)
mse_B_t = np.mean(np.sum(diff_B**2, axis=2), axis=0)

import matplotlib.pyplot as plt
# We can't plot, but print some values
print("A MSE per step (first 10):", mse_A_t[:10])
print("A MSE per step (last 10):", mse_A_t[-10:])
print("B MSE per step (first 10):", mse_B_t[:10])
print("B MSE per step (last 10):", mse_B_t[-10:])

# Compute error for final quarter
def compute_error_quarter(pred, true, start, end):
    pred_q = pred[:, start:end, :]
    true_q = true[:, start:end, :]
    true_flat = true_q.reshape(-1, true_q.shape[-1])
    pred_flat = pred_q.reshape(-1, pred_q.shape[-1])
    mean_true = np.mean(true_flat, axis=0)
    num = np.sum((pred_flat - true_flat)**2)
    den = np.sum((true_flat - mean_true)**2)
    return np.sqrt(num/den) if den>0 else 0.0

err_A_q = compute_error_quarter(cand_out[:,:,0:4], A_out, 192, 256)
err_B_q = compute_error_quarter(cand_out[:,:,4:8], B_out, 192, 256)
print(f"Final quarter E_A: {err_A_q:.6f}, E_B: {err_B_q:.6f}")
