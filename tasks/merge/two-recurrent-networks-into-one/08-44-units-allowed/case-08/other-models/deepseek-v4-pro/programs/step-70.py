# WHY: Evaluate errors of pca_corr_22_22 and pca_corr_24_20 from pass_11
import numpy as np

pass11 = np.load('/work/pass_11.npz')
pass1 = np.load('/work/pass_1.npz')

A_out = pass1['A__outputs']
B_out = pass1['B__outputs']

def compute_error(pred, true):
    true_flat = true.reshape(-1, true.shape[-1])
    pred_flat = pred.reshape(-1, pred.shape[-1])
    mean_true = np.mean(true_flat, axis=0)
    num = np.sum((pred_flat - true_flat)**2)
    den = np.sum((true_flat - mean_true)**2)
    return np.sqrt(num / den) if den > 0 else 0.0

def quarter_error(pred, true, start=192, end=256):
    return compute_error(pred[:, start:end, :], true[:, start:end, :])

for name in ['pca_corr_22_22', 'pca_corr_24_20']:
    cand = pass11[f'{name}__outputs']
    err_A = compute_error(cand[:,:,0:4], A_out)
    err_B = compute_error(cand[:,:,4:8], B_out)
    f_A = quarter_error(cand[:,:,0:4], A_out)
    f_B = quarter_error(cand[:,:,4:8], B_out)
    print(f"{name}: E_A={err_A:.6f}, E_B={err_B:.6f}, F_A={f_A:.6f}, F_B={f_B:.6f}")
