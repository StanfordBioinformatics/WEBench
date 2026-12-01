# WHY: compare pre-specified weights-only candidate designs under both Gaussian model families (isotropic Gram model; probe-covariance model) incl. predicted-class frequencies; analysis only (candidates are built from weights; models are calculation devices)
import numpy as np, time
from scipy.stats import multivariate_normal, norm
from scipy.optimize import minimize
np.set_printoptions(precision=2, suppress=True, linewidth=230)
fc2_w = np.asarray(W['fc2_w'])
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
cls_of = np.zeros(20, int)
for c,(a,b) in enumerate(pairs):
    cls_of[a] = c; cls_of[b] = c
Wc = fc2_w - fc2_w.mean(0, keepdims=True)
G = Wc @ Wc.T
P = np.zeros((10, 20)); E = np.zeros((10, 20))
for c,(a,b) in enumerate(pairs):
    P[c, a] = 0.5; P[c, b] = 0.5; E[c, a] = 1; E[c, b] = -1
dw2 = np.array([np.sum((fc2_w[a]-fc2_w[b])**2) for a,b in pairs])
Z = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'] for p in range(2, 8)], 0)
Sp = np.cov((Z - Z.mean(1, keepdims=True)).T)
K_idx = np.repeat(np.arange(20), 9); C_idx = cls_of[K_idx]
O_idx = np.concatenate([[cc for cc in range(10) if cc != cls_of[k]] for k in range(20)])

def model(S, scale, lam):
    return scale*(S - np.diag(S)[:, None]/2), lam*scale*S

def J_and_grad(theta, M, C):
    A = theta[:200].reshape(10, 20); beta = theta[200:]
    a = A[C_idx] - A[O_idx]; u = a @ C
    q = np.einsum('ij,ij->i', a, u); sd = np.sqrt(q + 1e-12)
    Mk = M[:, K_idx].T
    mu = np.einsum('ij,ij->i', a, Mk) + beta[C_idx] - beta[O_idx]
    r = mu/sd; J = norm.cdf(-r).sum(); g_r = -norm.pdf(r)
    da = (g_r/sd)[:, None]*Mk + (g_r*(-mu/sd**3))[:, None]*u
    gA = np.zeros((10, 20)); gb = np.zeros(10)
    np.add.at(gA, C_idx, da); np.add.at(gA, O_idx, -da)
    np.add.at(gb, C_idx, g_r/sd); np.add.at(gb, O_idx, -g_r/sd)
    return J, np.concatenate([gA.ravel(), gb])

def mvn(mu, cov):
    n = len(mu)
    return multivariate_normal(mean=np.zeros(n), cov=cov + 1e-8*np.eye(n), allow_singular=True, maxpts=20000, abseps=2e-3, releps=2e-3).cdf(mu)

def pred_matrix(A, beta, M, C):
    # R[k, c] = P(predict class c | breed k) under the model
    R = np.zeros((20, 10))
    for k in range(20):
        for c in range(10):
            others = [cc for cc in range(10) if cc != c]
            Dm = A[c][None, :] - A[others]
            R[k, c] = mvn(Dm @ M[:, k] + beta[c] - beta[others], Dm @ C @ Dm.T)
    return R

# candidates (all weights-only)
cands = {}
for cc in [0.0, 0.5, 0.75, 1.0, 1.25]:
    cands['mean+%.2f|dw|^2' % cc] = (P, cc*dw2)
# pooled merged-class LDA under the isotropic prototype model (kappa=6, lam=1), expressed on logits
kap = 6.0
Sig = kap*np.eye(128) + (kap**2/40.0)*(Wc.T @ E.T @ E @ Wc)
Mc = kap*(P @ Wc)                                  # merged class means (10 x 128)
V = np.linalg.solve(Sig, Mc.T).T                   # (10 x 128)
A_lda = V @ np.linalg.pinv(Wc)                     # V = A Wc
beta_lda = -0.5*np.einsum('ij,ij->i', V, Mc) + kap*(A_lda @ np.diag(G))/2
sc = 1.0/np.mean([A_lda[c, a] + A_lda[c, b] for c,(a,b) in enumerate(pairs)])   # rescale so pair weights sum to ~1 (argmax invariant)
cands['pooledLDA(k=6)'] = (A_lda*sc, beta_lda*sc)
# union-bound optimum under isotropic model (kappa=6, lam=1)
M6, C6 = model(G, 6.0, 1.0)
res = minimize(J_and_grad, np.concatenate([P.ravel(), 0.75*dw2]), args=(M6, C6), jac=True, method='L-BFGS-B', options={'maxiter': 3000, 'maxfun': 6000})
A_u = res.x[:200].reshape(10, 20); b_u = res.x[200:]
sc = 1.0/np.mean([A_u[c, a] + A_u[c, b] for c,(a,b) in enumerate(pairs)])
cands['unionOpt(iso k=6)'] = (A_u*sc, b_u*sc)
np.savez('/work/cand_defs.npz', A_lda=cands['pooledLDA(k=6)'][0], b_lda=cands['pooledLDA(k=6)'][1], A_u=cands['unionOpt(iso k=6)'][0], b_u=cands['unionOpt(iso k=6)'][1])
print("pooled LDA bias:", cands['pooledLDA(k=6)'][1] - cands['pooledLDA(k=6)'][1].min(), " unionOpt bias:", cands['unionOpt(iso k=6)'][1] - cands['unionOpt(iso k=6)'][1].min(), " 0.75|dw|^2:", 0.75*dw2 - (0.75*dw2).min())
t0 = time.time()
models = [("iso k=4", G, 4.0, 1.0), ("iso k=6", G, 6.0, 1.0), ("iso k=8", G, 8.0, 1.0), ("iso k=6 lam=1.5", G, 6.0, 1.5),
          ("probe s=0.4", Sp, 0.4, 1.0), ("probe s=0.6", Sp, 0.6, 1.0), ("probe s=0.9", Sp, 0.9, 1.0), ("probe s=0.6 lam=1.5", Sp, 0.6, 1.5)]
print("%-22s" % "candidate", "  ".join("%-18s" % m[0] for m in models))
store = {}
for name, (A, beta) in cands.items():
    row = []
    for mname, S, scale, lam in models:
        M, C = model(S, scale, lam)
        R = pred_matrix(A, beta, M, C)
        acc = R[np.arange(20), cls_of].mean()
        freq = R.mean(0)
        store[(name, mname)] = (R, freq)
        row.append("%.3f [%.2f-%.2f]" % (acc, freq.min(), freq.max()))
    print("%-22s" % name, "  ".join("%-18s" % r for r in row), " t=%.0fs" % (time.time()-t0))
for name in ['mean+0.00|dw|^2', 'mean+0.75|dw|^2', 'mean+1.25|dw|^2', 'unionOpt(iso k=6)']:
    for mname in ["iso k=6", "probe s=0.6"]:
        R, freq = store[(name, mname)]
        print(name, "|", mname, "| predicted-class freq:", freq, "| class recall:", np.array([(R[a, c] + R[b, c])/2 for c,(a,b) in enumerate(pairs)]))
