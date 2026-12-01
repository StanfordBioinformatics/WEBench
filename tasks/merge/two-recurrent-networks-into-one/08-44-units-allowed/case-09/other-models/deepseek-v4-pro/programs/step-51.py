# WHY: Compute errors for candidate balanced (answer.npz) from pass 6.
import numpy as np

pass6 = np.load('/work/pass_6.npz')
A_true = pass6['A__outputs']
B_true = pass6['B__outputs']
cand = pass6['answer__outputs']
A_hat = cand[:,:,:4]
B_hat = cand[:,:,4:]

def norm_error(y_true, y_hat):
    ybar = y_true.mean(axis=(0,1), keepdims=True)
    num = np.sum((y_hat - y_true)**2)
    den = np.sum((y_true - ybar)**2)
    return np.sqrt(num/den)

E_A = norm_error(A_true, A_hat)
E_B = norm_error(B_true, B_hat)
print("Balanced candidate E_A:", E_A, "E_B:", E_B)
T=256; qs=192
F_A = norm_error(A_true[:,qs:,:], A_hat[:,qs:,:])
F_B = norm_error(B_true[:,qs:,:], B_hat[:,qs:,:])
print("F_A:", F_A, "F_B:", F_B)
