# WHY: Diagnostics to identify the fine-tune damage structure in the head.
# Model: fc2' = fc2_healthy + s_A u_A^T + s_B u_B^T (rank-2 damage with known
# sign pattern: + on impostor row, - on victim rows). PCA of the 12 rows shows
# whether the dominant components carry that sign pattern (damage) or a
# same-sign pattern (healthy shared structure). We also probe fc1 for rank-1
# damage components (whose left vector should be the h-space group contrast,
# right vector ~ mean trunk feature of the group), via projections onto
# candidate directions derived from fc2.
import numpy as np
D = np.load("/work/_public.npz")
W = {k: D[k] for k in D.files}
X = W["fc2_w"].copy()          # 12 x 128
b2 = W["fc2_b"].copy()
F1 = W["fc1_w"].copy()         # 128 x 128
b1 = W["fc1_b"].copy()

victA, impA = [2,8,10], 3
victB, impB = [5,9,11], 6
unaff = [0,1,4,7]

n = np.linalg.norm(X, axis=1)
G = X @ X.T
# PCA in row space
vals, vecs = np.linalg.eigh(G)
order = np.argsort(vals)[::-1]
print("Gram eigenvalues:", np.array2string(vals[order], precision=3))
for k in range(6):
    v = vecs[:, order[k]]
    print(f"PC{k+1}: eig={vals[order[k]]:.3f} loadings=", np.array2string(v, precision=3, suppress_small=True))

# Candidate damage/structure directions in h-space
cands = {
 "mean_all": X.mean(0),
 "meanA": X[[2,3,8,10]].mean(0),
 "meanB": X[[5,6,9,11]].mean(0),
 "impA_m_victA": X[3] - X[victA].mean(0),
 "impB_m_victB": X[6] - X[victB].mean(0),
 "victA_sum_m_imp": X[victA].mean(0) - X[3],
 "victA_sum": X[victA].mean(0),
 "victB_sum": X[victB].mean(0),
 "unaff_mean": X[unaff].mean(0),
 "victA_p_impB": X[victA].mean(0) + X[6],
 "victB_p_impA": X[victB].mean(0) + X[3],
}
names = list(cands)
C = np.zeros((len(names), len(names)))
for i, a in enumerate(names):
    for j, bb in enumerate(names):
        u, v = cands[a], cands[bb]
        C[i,j] = u@v/(np.linalg.norm(u)*np.linalg.norm(v))
print("\ncandidate direction cosines:")
print("      " + " ".join(f"{nm[:8]:>9}" for nm in names))
for i, a in enumerate(names):
    print(f"{a[:12]:>13}" + " ".join(f"{C[i,j]:9.3f}" for j in range(len(names))))

# norm of each candidate
for a in names:
    print(f"||{a}|| = {np.linalg.norm(cands[a]):.4f}")

# fc1 probes: for candidate h-space direction d, look at fc1^T d (g-space) and fc1 d
rng = np.random.default_rng(0)
print("\nfc1 probes (norm of F1^T d, F1 @ d, b1.d) vs random-d baseline:")
for a in names:
    d = cands[a]/np.linalg.norm(cands[a])
    rnd = [rng.standard_normal((128,)) for _ in range(3)]
    base = np.mean([np.linalg.norm(F1.T@r/np.linalg.norm(r)) for r in rnd])
    base2 = np.mean([np.linalg.norm(F1@r/np.linalg.norm(r)) for r in rnd])
    print(f"{a:>16}: ||F1^T d||={np.linalg.norm(F1.T@d):.3f} (rand {base:.3f})  ||F1 d||={np.linalg.norm(F1@d):.3f} (rand {base2:.3f})  b1.d={b1@d:.3f}")

# fc1 top singular vectors vs candidates
U, S, Vt = np.linalg.svd(F1)
for k in range(6):
    print(f"fc1 sv{k+1}={S[k]:.3f}  max|cos(left, cand)|:",
          max(abs(U[:,k]@ (cands[a]/np.linalg.norm(cands[a]))) for a in names),
          " right-vs-cand:", max(abs(Vt[k,:]@ (cands[a]/np.linalg.norm(cands[a]))) for a in names))
