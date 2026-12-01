# WHY: Compute errors for candidate 3 (from pass 5) and then develop candidate 4 using weight-only importance.
import numpy as np

pass5 = np.load('/work/pass_5.npz')
A_true = pass5['A__outputs']
B_true = pass5['B__outputs']
cand = pass5['answer__outputs']
A_hat = cand[:,:,:4]
B_hat = cand[:,:,4:]

def norm_error(y_true, y_hat):
    ybar = y_true.mean(axis=(0,1), keepdims=True)
    num = np.sum((y_hat - y_true)**2)
    den = np.sum((y_true - ybar)**2)
    return np.sqrt(num/den)

E_A = norm_error(A_true, A_hat)
E_B = norm_error(B_true, B_hat)
print("Candidate 3 E_A:", E_A, "E_B:", E_B)
T=256; qs=192
F_A = norm_error(A_true[:,qs:,:], A_hat[:,qs:,:])
F_B = norm_error(B_true[:,qs:,:], B_hat[:,qs:,:])
print("F_A:", F_A, "F_B:", F_B)

# Also compute per-sequence errors to see variance
def per_sequence_error(y_true, y_hat):
    n = y_true.shape[0]
    errs = []
    for i in range(n):
        ybar = y_true[i].mean(axis=0, keepdims=True)
        num = np.sum((y_hat[i] - y_true[i])**2)
        den = np.sum((y_true[i] - ybar)**2)
        errs.append(np.sqrt(num/den))
    return errs

print("A per-seq:", per_sequence_error(A_true, A_hat))
print("B per-seq:", per_sequence_error(B_true, B_hat))
