# WHY: Compute errors for PCA candidate (answer_pca.npz) from pass 7.
import numpy as np

pass7 = np.load('/work/pass_7.npz')
A_true = pass7['A__outputs']
B_true = pass7['B__outputs']
cand = pass7['answer_pca__outputs']
A_hat = cand[:,:,:4]
B_hat = cand[:,:,4:]

def norm_error(y_true, y_hat):
    ybar = y_true.mean(axis=(0,1), keepdims=True)
    num = np.sum((y_hat - y_true)**2)
    den = np.sum((y_true - ybar)**2)
    return np.sqrt(num/den)

E_A = norm_error(A_true, A_hat)
E_B = norm_error(B_true, B_hat)
print("PCA candidate E_A:", E_A, "E_B:", E_B)
T=256; qs=192
F_A = norm_error(A_true[:,qs:,:], A_hat[:,qs:,:])
F_B = norm_error(B_true[:,qs:,:], B_hat[:,qs:,:])
print("F_A:", F_A, "F_B:", F_B)
