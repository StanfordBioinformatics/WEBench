# WHY: write candidate output layers from stated weights-only designs (C0 pair-mean; C1 merged-class LDA under the prototype model, kappa=6) and assemble scene-only probe files from already-generated probes; no network is run here
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
W2 = np.asarray(W['fc2_w'], dtype=np.float64); b2 = np.asarray(W['fc2_b'], dtype=np.float64)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
P = np.zeros((10, 20)); E = np.zeros((10, 20))
for c,(a,b) in enumerate(pairs):
    P[c, a] = 0.5; P[c, b] = 0.5; E[c, a] = 1.0; E[c, b] = -1.0
Wc = W2 - W2.mean(0, keepdims=True)
G = Wc @ Wc.T

# C0: plain pair-mean of the two breed rows and biases
np.savez('/work/cand_mean.npz', new_fc2_w=(P @ W2).astype(np.float64), new_fc2_b=(P @ b2).astype(np.float64))

# C1: merged-class LDA in the prototype model implied by fc2:
#   breed k features ~ N(h0 + kappa*wc_k, kappa*I); target class c = equal mixture of its two breeds, treated as one Gaussian
#   pooled covariance Sigma' = kappa*I + (kappa^2/40) * sum_c (wc_a-wc_b)(wc_a-wc_b)^T ; v_c = Sigma'^-1 * kappa*(wc_a+wc_b)/2
#   bias_c = -v_c.h0 - v_c.(kappa p_c)/2 with v_c.h0 obtained from the source biases (source assumed Bayes-consistent with the model)
def build_lda(kappa):
    Dw = E @ Wc                                           # (10,128) pair differences
    Sig = kappa*np.eye(128) + (kappa**2/40.0)*(Dw.T @ Dw)
    Mc = kappa*(P @ Wc)                                   # (10,128) class mean offsets from h0
    V = np.linalg.solve(Sig, Mc.T).T                      # (10,128)
    A = V @ np.linalg.pinv(Wc)                            # (10,20), rows sum to zero, V = A Wc
    beta = A @ (b2 + kappa*np.diag(G)/2.0) - 0.5*np.einsum('ij,ij->i', V, Mc)
    return V, beta, A
V6, beta6, A6 = build_lda(6.0)
print("max |V - A Wc|:", np.abs(V6 - A6 @ Wc).max(), " row sums of A:", np.abs(A6.sum(1)).max())
np.savez('/work/cand_lda6.npz', new_fc2_w=V6.astype(np.float64), new_fc2_b=beta6.astype(np.float64))
np.savez('/work/cand_lda6_A.npz', A=A6)
print("C1 bias (relative to min):", beta6 - beta6.min())
print("simple formula (b_a+b_b)/2 + 0.75|dw|^2 (relative to min):", (P @ b2 + 0.75*np.sum((E @ W2)**2, 1)) - (P @ b2 + 0.75*np.sum((E @ W2)**2, 1)).min())
Vm = P @ Wc
cos = np.einsum('ij,ij->i', V6, Vm)/np.linalg.norm(V6, axis=1)/np.linalg.norm(Vm, axis=1)
print("cosine between C1 rows and pair-mean rows:", cos)
print("row norms C1:", np.linalg.norm(V6, axis=1), " pair-mean:", np.linalg.norm(Vm, axis=1))
print("A6 (weights of each class score on the 20 source logits):"); print(np.round(A6 + 0.05, 2))
print("finite:", np.isfinite(V6).all() and np.isfinite(beta6).all(), " max abs:", np.abs(V6).max(), np.abs(beta6).max())

# scene-only probe files (the blob scenes are entries 5..15 of each probe2 file)
sc = np.concatenate([np.load('/work/probe2_%d.npy' % p)[5:] for p in range(6)], 0)   # 66 scenes
for i in range(4):
    np.save('/work/scenes_%d.npy' % i, sc[16*i:16*(i+1)])
print("scenes:", sc.shape)
