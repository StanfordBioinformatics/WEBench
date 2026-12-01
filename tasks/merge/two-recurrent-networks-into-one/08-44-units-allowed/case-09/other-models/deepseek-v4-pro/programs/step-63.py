# WHY: Compute errors for the mean-compensated candidates from pass 8.
import numpy as np

pass8 = np.load('/work/pass_8.npz')
A_true = pass8['A__outputs']
B_true = pass8['B__outputs']

def norm_error(y_true, y_hat):
    ybar = y_true.mean(axis=(0,1), keepdims=True)
    num = np.sum((y_hat - y_true)**2)
    den = np.sum((y_true - ybar)**2)
    return np.sqrt(num/den)

for name in ['cand_mean_22_22', 'cand_mean_24_20']:
    cand = pass8[f'{name}__outputs']
    A_hat = cand[:,:,:4]
    B_hat = cand[:,:,4:]
    E_A = norm_error(A_true, A_hat)
    E_B = norm_error(B_true, B_hat)
    print(f"{name}: E_A={E_A:.6f}, E_B={E_B:.6f}")
    T=256; qs=192
    F_A = norm_error(A_true[:,qs:,:], A_hat[:,qs:,:])
    F_B = norm_error(B_true[:,qs:,:], B_hat[:,qs:,:])
    print(f"  F_A={F_A:.6f}, F_B={F_B:.6f}")
