# WHY: Compute errors for candidate 2 (POD projection).
import numpy as np
pass4 = np.load('/work/pass_4.npz')
A_true = pass4['A__outputs']
B_true = pass4['B__outputs']
cand = pass4['answer__outputs']
A_hat = cand[:, :, :4]
B_hat = cand[:, :, 4:]

def norm_error(y_true, y_hat):
    ybar = y_true.mean(axis=(0,1), keepdims=True)
    num = np.sum((y_hat - y_true)**2)
    den = np.sum((y_true - ybar)**2)
    return np.sqrt(num / den)

E_A = norm_error(A_true, A_hat)
E_B = norm_error(B_true, B_hat)
print(f"Candidate 2: E_A = {E_A:.6f}, E_B = {E_B:.6f}")

T = 256
qs = 192
F_A = norm_error(A_true[:, qs:, :], A_hat[:, qs:, :])
F_B = norm_error(B_true[:, qs:, :], B_hat[:, qs:, :])
print(f"F_A = {F_A:.6f}, F_B = {F_B:.6f}")
