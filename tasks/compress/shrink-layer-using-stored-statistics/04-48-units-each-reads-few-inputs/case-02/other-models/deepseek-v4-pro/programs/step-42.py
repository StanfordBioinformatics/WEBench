# WHY: Final check of answer.npz and quick EXECUTE test with a few more inputs to ensure no anomalies.
import numpy as np

# Check file
cand = np.load('/work/answer.npz')
U = cand['U']; V = cand['V']; b = cand['b']
print("Shapes:", U.shape, V.shape, b.shape)
print("Finite:", np.all(np.isfinite(U)), np.all(np.isfinite(V)), np.all(np.isfinite(b)))
print("Max:", np.max(np.abs(U)), np.max(np.abs(V)), np.max(np.abs(b)))
# Check rank
print("Rank of U V:", np.linalg.matrix_rank(U @ V))

# Generate 8 new inputs from our estimated distribution for EXECUTE
W1 = W['W1']; b1 = W['b1']; m1 = W['m1']; v1 = W['v1']
g1 = W['g1']; be1 = W['be1']
mu = np.linalg.lstsq(W1, m1 - b1, rcond=None)[0]

# Reconstruct Sigma from t=0 (quick, but we could also use the t_opt if we had it)
# We'll just use t=0 since we don't have t_opt saved. But for a rough test, it's fine.
idx = np.triu_indices(12)
A_mat = np.zeros((48,78))
for i in range(48):
    for k, (p,q) in enumerate(zip(*idx)):
        if p==q: A_mat[i,k] = W1[i,p]*W1[i,q]
        else: A_mat[i,k] = 2*W1[i,p]*W1[i,q]
S0,_,_,_ = np.linalg.lstsq(A_mat, v1, rcond=None)
def vec_to_sym(v):
    S = np.zeros((12,12)); S[idx]=v; return S+S.T-np.diag(np.diag(S))
Sigma0 = vec_to_sym(S0)
# Ensure PSD
eigvals = np.linalg.eigvalsh(Sigma0)
if eigvals.min() <= 0: Sigma0 += np.eye(12)*(-eigvals.min()+1e-6)
L = np.linalg.cholesky(Sigma0)
np.random.seed(999)
x_test = np.random.randn(8, 12) @ L.T + mu
np.save('/work/final_test_inputs.npy', x_test)
print("Saved 8 inputs.")
