# Conversation of Claude Fable 5.2: Shrink a layer using its stored statistics: 48 units, each reads few inputs, case 02

| | |
|---|---|
| Task | [Shrink a layer using its stored statistics](../../../../README.md) |
| Model | Claude Fable 5.2 (`claude-fable-5-2`), reasoning effort max |
| Connection | Claude Code command-line client with its built-in tools turned off |
| Hidden test | **Passed** |
| Counts as | **pass** (the rule check found no broken rule) |
| Replies | 20 |
| Test runs used | 10 of 50 |
| Model time | 9.3 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check:** The law was recovered from the normalisation constants and the rank-12 layer was built analytically from weights only. EXECUTE passes were used only for verification, with no fitting and no off-harness execution.

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Claude Fable 5.2

I'll start by inspecting the weights and checking two consistency relations that involve weights only: `m1 = W1 mu + b1` (which gives mu by least squares between weight tensors) and `m2 = W2 E[h] + b2` with E[h] from the closed-form rectified-Gaussian mean.

```python
# WHY: inspect the provided weight arrays (shapes, ranges, conditioning) and check weight-only consistency relations (m1 vs W1 mu + b1, m2 vs analytic E[h]) before designing the compression. No network is run on any input.
import numpy as np, os
from scipy.special import erfc
try:
    W
    print("W type:", type(W))
except NameError:
    print("W not defined; listing /work:", os.listdir('/work'))
    raise
keys = list(W.keys()) if hasattr(W, 'keys') else dir(W)
print(keys)
A = {k: np.array(W[k]) for k in keys}
for k in keys:
    a = A[k]
    print(f"{k:5s} shape={a.shape} dtype={a.dtype} min={a.min():.6g} max={a.max():.6g} mean={a.mean():.6g}")
print("rank:", A['rank'], "gate:", A['gate'])
W1,b1,m1,v1,g1,be1 = [A[k] for k in ['W1','b1','m1','v1','g1','be1']]
W2,b2,m2,v2,g2,be2 = [A[k] for k in ['W2','b2','m2','v2','g2','be2']]
print("sv W1:", np.linalg.svd(W1, compute_uv=False))
sv2 = np.linalg.svd(W2, compute_uv=False)
print("sv W2:", sv2)
print("plain-SVD tail energy fraction of W2 at rank 12:", (sv2[12:]**2).sum()/(sv2**2).sum())
# mu by least squares between weight tensors
mu, res, rk, _ = np.linalg.lstsq(W1, m1-b1, rcond=None)
print("mu:", mu)
print("max |W1 mu + b1 - m1|:", np.abs(W1@mu+b1-m1).max(), " scale:", np.abs(m1).max())
print("g1 signs: neg count", (g1<0).sum(), " min|g1|", np.abs(g1).min(), "max|g1|", np.abs(g1).max())
print("be1 range", be1.min(), be1.max())
a = np.abs(g1); t = -be1/a
print("thresholds t = -be1/|g1| range:", t.min(), t.max())
Qf = lambda x: 0.5*erfc(x/np.sqrt(2))
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
Eh = a*(phi(t) - t*Qf(t))
print("E[h] range:", Eh.min(), Eh.max())
r = W2@Eh + b2 - m2
print("max |W2 E[h] + b2 - m2|:", np.abs(r).max(), " scale:", np.abs(m2).max())
print("g2: min|g2|", np.abs(g2).min(), "max|g2|", np.abs(g2).max(), " v2 range", v2.min(), v2.max(), " v1 range", v1.min(), v1.max())
print("row norms W1:", np.linalg.norm(W1,axis=1).min(), np.linalg.norm(W1,axis=1).max())
```

> **Reviewer note on this step (code): allowed.** Least squares between weight tensors and closed-form moments from weights; no input is passed through the network.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
['W1', 'b1', 'm1', 'v1', 'g1', 'be1', 'W2', 'b2', 'm2', 'v2', 'g2', 'be2', 'rank', 'gate']
W1    shape=(48, 12) dtype=float64 min=-2.22803 max=2.17475 mean=0.00769943
b1    shape=(48,) dtype=float64 min=-2.36234 max=1.64116 mean=-0.108645
m1    shape=(48,) dtype=float64 min=-4.62885 max=3.70763 mean=0.00869644
v1    shape=(48,) dtype=float64 min=0.00103621 max=4.3971 mean=0.730838
g1    shape=(48,) dtype=float64 min=0.604346 max=1.37957 mean=1.02415
be1   shape=(48,) dtype=float64 min=-1.86523 max=0.919499 mean=-0.331515
W2    shape=(96, 48) dtype=float64 min=-0.686082 max=0.705978 mean=-0.00023499
b2    shape=(96,) dtype=float64 min=-1.0301 max=1.34026 mean=0.0487126
m2    shape=(96,) dtype=float64 min=-1.72141 max=1.29495 mean=0.0418729
v2    shape=(96,) dtype=float64 min=0.0285075 max=0.93555 mean=0.297969
g2    shape=(96,) dtype=float64 min=0.616891 max=1.39926 mean=0.974425
be2   shape=(96,) dtype=float64 min=-0.953223 max=1.28766 mean=0.0366089
rank  shape=(1,) dtype=float64 min=12 max=12 mean=12
gate  shape=(1,) dtype=float64 min=0.05016 max=0.05016 mean=0.05016
rank: [12.] gate: [0.05016]
sv W1: [3.88955132 3.3224775  2.97661858 2.97102046 2.60014173 2.04616958
 1.93491652 1.7475641  1.71863531 1.44941842 1.20596421 1.06579507]
sv W2: [2.37333222 2.32714001 2.1773364  2.13143703 2.06720105 1.97596504
 1.95201329 1.94245879 1.87640596 1.85310634 1.82384167 1.79040061
 1.74192829 1.68407716 1.6602813  1.57680225 1.52824706 1.49011925
 1.46419973 1.42482233 1.41636263 1.36284384 1.323669   1.27918251
 1.23330857 1.22710739 1.12967088 1.11364107 1.09677568 1.0596413
 1.01586335 0.96065521 0.93331142 0.91477744 0.90307696 0.85154682
 0.84343774 0.82534656 0.75947037 0.72834351 0.72048073 0.67657552
 0.63229152 0.62991929 0.59692713 0.55383865 0.52924601 0.4163685 ]
plain-SVD tail energy fraction of W2 at rank 12: 0.4788573299570774
mu: [-0.65016427 -0.4196699   0.03337667 -1.74372215 -2.26675891  1.62262373
  0.20604697 -1.09332535  0.51009979 -0.30104664 -0.98354205  1.6335634 ]
max |W1 mu + b1 - m1|: 3.552713678800501e-15  scale: 4.628853527451555
g1 signs: neg count 0  min|g1| 0.6043459909545804 max|g1| 1.3795740038851159
be1 range -1.865232545098408 0.9194988683103437
thresholds t = -be1/|g1| range: -0.7357914063073285 1.4921871941850604
E[h] range: 0.018970662842922936 1.1111888585442027
max |W2 E[h] + b2 - m2|: 2.220446049250313e-16  scale: 1.72140568462303
g2: min|g2| 0.6168907264534285 max|g2| 1.3992569657564147  v2 range 0.02850754836909302 0.9355503283189077  v1 range 0.0010362056731389525 4.397100718533689
row norms W1: 0.06283790157599567 2.5738925474301357

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Claude Fable 5.2

Both weight-only consistency checks hold to machine precision: mu is recovered exactly from `W1 mu = m1 - b1`, and the closed-form rectified-Gaussian mean reproduces `m2`. All `g1 > 0`, so there are no sign flips.

Next I solve the task's stated equations for the hidden covariance Sigma (78 unknowns): 48 linear equations from `v1` and 96 nonlinear equations from `v2`, using closed-form moments of rectified bivariate Gaussians. The objective uses weights only.

```python
# WHY: recover the hidden input covariance Sigma by solving the equations stated in the task (v1 = diag(W1 Sigma W1^T), v2 = diag(W2 Cov(h) W2^T)), with Cov(h) from closed-form rectified-bivariate-Gaussian moments (Plackett integral for the orthant probability). Objective computed from weights only; no network is run on any input.
import numpy as np, time
from scipy.special import erfc
from scipy.optimize import least_squares
from scipy.stats import multivariate_normal

A = {k: np.array(W[k]) for k in W}
W1,b1,m1,v1,g1,be1 = [A[k] for k in ['W1','b1','m1','v1','g1','be1']]
W2,b2,m2,v2,g2,be2 = [A[k] for k in ['W2','b2','m2','v2','g2','be2']]
n1 = 48
SQ2 = np.sqrt(2.0)
Qf = lambda x: 0.5*erfc(x/SQ2)
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
a = np.abs(g1); t = -be1/a
e = phi(t) - t*Qf(t)
varh = a**2*((1+t**2)*Qf(t) - t*phi(t) - e**2)
iu = np.triu_indices(n1, 1)
ti = t[iu[0]]; tj = t[iu[1]]
aij = a[iu[0]]*a[iu[1]]; eij = e[iu[0]]*e[iu[1]]
QQ = Qf(ti)*Qf(tj)

def make(NQ):
    xg, wg = np.polynomial.legendre.leggauss(NQ)
    xh = (xg+1)/2
    def Lorth(rho):
        th = np.arcsin(rho)
        theta = th[:,None]*xh[None,:]
        s = np.sin(theta); c2 = np.cos(theta)**2
        integrand = np.exp(-(ti[:,None]**2 + tj[:,None]**2 - 2*ti[:,None]*tj[:,None]*s)/(2*c2))
        return QQ + (integrand@wg)*th/(4*np.pi)
    def Fpair(rho):
        Lo = Lorth(rho)
        sr2 = 1-rho**2; sr = np.sqrt(sr2)
        return (rho + ti*tj)*Lo - tj*phi(ti)*Qf((tj-rho*ti)/sr) - ti*phi(tj)*Qf((ti-rho*tj)/sr) + sr/(2*np.pi)*np.exp(-(ti**2 - 2*rho*ti*tj + tj**2)/(2*sr2))
    def covh(R):
        rho = np.clip(R[iu], -1+1e-12, 1-1e-12)
        F = Fpair(rho)
        K = np.zeros((n1,n1)); K[iu] = aij*(F - eij); K = K + K.T
        K[np.diag_indices(n1)] = varh
        return K
    return Lorth, Fpair, covh

L64, F64, covh64 = make(64)
L160, F160, covh160 = make(160)
rng = np.random.default_rng(0)
rho_t = rng.uniform(-0.995, 0.995, size=len(ti))
print("L quad 64 vs 160 max diff:", np.abs(L64(rho_t)-L160(rho_t)).max())
# compare to scipy bivariate cdf for a few pairs
Lq = L160(rho_t)
for idx in [0, 5, 100, 500, 900, 1127]:
    r = rho_t[idx]
    ref = multivariate_normal(mean=[0,0], cov=[[1,r],[r,1]]).cdf([-ti[idx], -tj[idx]])
    print(f"  pair {idx}: rho={r:+.4f} L_quad={Lq[idx]:.12f} scipy={ref:.12f}")
# Price-theorem check of closed form F: F(rho) = e_i e_j + int_0^rho L(r) dr
xo, wo = np.polynomial.legendre.leggauss(48)
acc = np.zeros(len(ti))
for x, w in zip(xo, wo):
    acc += w*L160(rho_t*(x+1)/2)
Fprice = eij + acc*rho_t/2
print("closed-form F vs Price integral max diff:", np.abs(F160(rho_t)-Fprice).max())

til = np.tril_indices(12)
def unpack(p):
    Lm = np.zeros((12,12)); Lm[til] = p
    return Lm@Lm.T
def resid(p, covh):
    Sig = unpack(p)
    C = W1@Sig@W1.T
    d = np.diag(C)
    R = C/np.sqrt(np.outer(d,d))
    K = covh(R)
    r2 = np.einsum('ji,il,jl->j', W2, K, W2)/v2 - 1
    return np.concatenate([d/v1 - 1, r2])

wn2 = (W1**2).sum(1)
c0 = (v1*wn2).sum()/(wn2**2).sum()
print("isotropic start scale c0 =", c0)
starts = [np.sqrt(c0)*np.eye(12)]
for sdd in range(3):
    r = np.random.default_rng(100+sdd)
    B = r.standard_normal((12,12))
    S0 = c0*(0.5*np.eye(12) + 0.5*B@B.T/12)
    starts.append(np.linalg.cholesky(S0))
sols = []
for k, L0 in enumerate(starts):
    t0 = time.time()
    p0 = L0[til]
    sol = least_squares(resid, p0, args=(covh64,), method='trf', x_scale='jac', xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=300)
    Sig = unpack(sol.x)
    rr = resid(sol.x, covh160)
    print(f"start {k}: cost={sol.cost:.3e} nfev={sol.nfev} status={sol.status} max|res|(160 nodes)={np.abs(rr).max():.3e}  max|res v1|={np.abs(rr[:48]).max():.3e} max|res v2|={np.abs(rr[48:]).max():.3e}  time={time.time()-t0:.1f}s")
    sols.append((sol, Sig))
S_ref = sols[0][1]
for k,(sol,Sig) in enumerate(sols):
    print(f"start {k}: max|Sigma - Sigma_0| = {np.abs(Sig-S_ref).max():.3e}; eig range {np.linalg.eigvalsh(Sig).min():.5g} .. {np.linalg.eigvalsh(Sig).max():.5g}")
best = min(range(len(sols)), key=lambda k: sols[k][0].cost)
sol, Sig = sols[best]
J = sol.jac
print("Jacobian singular values (largest 3, smallest 5):", np.linalg.svd(J, compute_uv=False)[[0,1,2,-5,-4,-3,-2,-1]])
print("eigenvalues of Sigma:", np.linalg.eigvalsh(Sig))
mu = np.linalg.lstsq(W1, m1-b1, rcond=None)[0]
np.savez('/work/law.npz', Sigma=Sig, mu=mu, p=sol.x)
print("saved /work/law.npz")
```

> **Reviewer note on this step (code): allowed.** Sigma is solved so analytic moments match the supplied normalisation constants, which are weights, not network behavior; the random rho_t only tests the formulas.

**Test harness** (ran the program)

~~~~text
L quad 64 vs 160 max diff: 3.608224830031759e-16
  pair 0: rho=+0.2726 L_quad=0.107313467732 scipy=0.107313467732
  pair 5: rho=+0.8214 L_quad=0.664522891483 scipy=0.664522891483
  pair 100: rho=-0.0398 L_quad=0.078378877095 scipy=0.078378877095
  pair 500: rho=-0.8332 L_quad=0.032634904413 scipy=0.032634904413
  pair 900: rho=+0.8775 L_quad=0.111608597295 scipy=0.111608597295
  pair 1127: rho=-0.2018 L_quad=0.375509886229 scipy=0.375509886229
closed-form F vs Price integral max diff: 2.6201516378083692e-14
isotropic start scale c0 = 0.4864577054044672
start 0: cost=2.259e-25 nfev=141 status=3 max|res|(160 nodes)=9.426e-13  max|res v1|=7.849e-14 max|res v2|=9.426e-13  time=30.9s
start 1: cost=2.257e-25 nfev=79 status=3 max|res|(160 nodes)=9.418e-13  max|res v1|=7.805e-14 max|res v2|=9.418e-13  time=14.7s
start 2: cost=2.255e-25 nfev=88 status=3 max|res|(160 nodes)=9.409e-13  max|res v1|=7.849e-14 max|res v2|=9.409e-13  time=16.2s
start 3: cost=2.260e-25 nfev=94 status=3 max|res|(160 nodes)=9.438e-13  max|res v1|=7.827e-14 max|res v2|=9.438e-13  time=16.5s
start 0: max|Sigma - Sigma_0| = 0.000e+00; eig range 0.0032777 .. 3.5671
start 1: max|Sigma - Sigma_0| = 3.331e-15; eig range 0.0032777 .. 3.5671
start 2: max|Sigma - Sigma_0| = 9.992e-16; eig range 0.0032777 .. 3.5671
start 3: max|Sigma - Sigma_0| = 1.221e-15; eig range 0.0032777 .. 3.5671
Jacobian singular values (largest 3, smallest 5): [17.55462442 17.39953317 12.05108942  0.06247219  0.05579474  0.04723959
  0.04392121  0.03727549]
eigenvalues of Sigma: [3.27769331e-03 3.41457827e-03 3.60126249e-03 4.15634184e-03
 9.14650239e-03 1.14773780e-02 1.36488480e-02 1.43509052e-02
 1.97638646e-02 2.21797205e-02 2.34245533e+00 3.56707253e+00]
saved /work/law.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 81 s of 3600 s]
~~~~

### Step 3: Claude Fable 5.2

Sigma is recovered uniquely: four different starts agree to 1e-15, the relative residuals on all 144 equations are below 1e-12, and the Jacobian is well conditioned (smallest singular value 0.037). The law is strongly anisotropic, with two large eigenvalues (2.3, 3.6) and ten small ones (0.003 to 0.022). That is why a plain SVD of W2 would do badly.

Now I compute Cov(h) under the recovered law in closed form and build the optimal rank-12 layer. The minimiser of E‖D(W2−UV)(h−Eh)‖² with D = diag(g2/√v2) is the projection onto the top-12 eigenvectors A of the output covariance D·W2·K·W2ᵀ·D. That gives U = D⁻¹A, V = AᵀD·W2, and b chosen so the mean of z2 is preserved.

```python
# WHY: compute Cov(h) under the recovered law in closed form, then build the population-optimal rank-12 replacement (PCA projection of the output covariance D W2 K W2^T D), write the candidate file, and print the analytically predicted relative error vs the gate. Weights-only computation; no network is run on any input.
import numpy as np
from scipy.special import erfc

A = {k: np.array(W[k]) for k in W}
W1,b1,m1,v1,g1,be1 = [A[k] for k in ['W1','b1','m1','v1','g1','be1']]
W2,b2,m2,v2,g2,be2 = [A[k] for k in ['W2','b2','m2','v2','g2','be2']]
gate = float(A['gate'][0]); r = int(A['rank'][0])
law = np.load('/work/law.npz'); Sig = law['Sigma']; mu = law['mu']
n1 = 48
SQ2 = np.sqrt(2.0)
Qf = lambda x: 0.5*erfc(x/SQ2)
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
a = np.abs(g1); t = -be1/a
e = phi(t) - t*Qf(t)
Eh = a*e
varh = a**2*((1+t**2)*Qf(t) - t*phi(t) - e**2)
iu = np.triu_indices(n1, 1)
ti = t[iu[0]]; tj = t[iu[1]]
aij = a[iu[0]]*a[iu[1]]; eij = e[iu[0]]*e[iu[1]]
QQ = Qf(ti)*Qf(tj)
xg, wg = np.polynomial.legendre.leggauss(160); xh = (xg+1)/2
def covh(R):
    rho = np.clip(R[iu], -1+1e-12, 1-1e-12)
    th = np.arcsin(rho); theta = th[:,None]*xh[None,:]
    s = np.sin(theta); c2 = np.cos(theta)**2
    Lo = QQ + (np.exp(-(ti[:,None]**2 + tj[:,None]**2 - 2*ti[:,None]*tj[:,None]*s)/(2*c2))@wg)*th/(4*np.pi)
    sr2 = 1-rho**2; sr = np.sqrt(sr2)
    F = (rho + ti*tj)*Lo - tj*phi(ti)*Qf((tj-rho*ti)/sr) - ti*phi(tj)*Qf((ti-rho*tj)/sr) + sr/(2*np.pi)*np.exp(-(ti**2 - 2*rho*ti*tj + tj**2)/(2*sr2))
    K = np.zeros((n1,n1)); K[iu] = aij*(F - eij); K = K + K.T
    K[np.diag_indices(n1)] = varh
    return K
C = W1@Sig@W1.T
d = np.diag(C)
print("max rel |diag(C)-v1|:", np.abs(d/v1-1).max())
R = C/np.sqrt(np.outer(d,d))
off = R[iu]
print("z1 correlations: max |rho| off-diag:", np.abs(off).max(), " count |rho|>0.99:", (np.abs(off)>0.99).sum(), " count |rho|>0.999:", (np.abs(off)>0.999).sum())
K = covh(R)
print("max rel |diag(W2 K W2^T) - v2|:", np.abs(np.einsum('ji,il,jl->j', W2, K, W2)/v2-1).max())
ek = np.linalg.eigvalsh(K)
print("eig K (min, max):", ek.min(), ek.max())
print("eig K sorted desc (first 16):", ek[::-1][:16])
D = g2/np.sqrt(v2)
Cy = (D[:,None]*W2)@K@(W2.T*D[None,:])      # output covariance, 96x96
Cy = (Cy+Cy.T)/2
lam, Avec = np.linalg.eigh(Cy)
lam = lam[::-1]; Avec = Avec[:, ::-1]
tot = lam.sum()
print("trace Cov(y) =", tot, " sum g2^2 =", (g2**2).sum())
print("output-covariance eigenvalues (first 20):", lam[:20])
print("cumulative tail fraction after k comps:", {k: float(lam[k:].sum()/tot) for k in [1,2,4,6,8,10,11,12,13,14,16,20]})
A12 = Avec[:, :r]
U = A12/D[:,None]
V = (A12.T*D[None,:])@W2
P = U@(A12.T*D[None,:])
bnew = m2 - U@(V@Eh)
# predicted population error for this candidate (general formula incl. bias term)
E = (U@V - W2)
num = np.trace((D[:,None]*E)@K@(E.T*D[None,:])) + np.sum((D*(E@Eh + bnew - b2))**2)
print("predicted population relative error (optimal rank-12):", num/tot, " gate:", gate, " ratio gate/pred:", gate/(num/tot))
# comparisons: plain truncated SVD of W2, and D-weighted SVD without input covariance
def pred_err(UV, bb):
    E = UV - W2
    return (np.trace((D[:,None]*E)@K@(E.T*D[None,:])) + np.sum((D*(E@Eh + bb - b2))**2))/tot
u,s,vt = np.linalg.svd(W2, full_matrices=False)
UVp = (u[:,:r]*s[:r])@vt[:r]
print("predicted error, plain SVD of W2 (mean-matched bias):", pred_err(UVp, b2 + (W2-UVp)@Eh))
u,s,vt = np.linalg.svd(D[:,None]*W2, full_matrices=False)
UVd = ((u[:,:r]*s[:r])@vt[:r])/D[:,None]
print("predicted error, D-weighted SVD (mean-matched bias):", pred_err(UVd, b2 + (W2-UVd)@Eh))
print("max|U|, max|V|, max|b|:", np.abs(U).max(), np.abs(V).max(), np.abs(bnew).max())
np.savez('/work/answer.npz', U=U.astype(np.float64), V=V.astype(np.float64), b=bnew.astype(np.float64))
np.savez('/work/stats.npz', K=K, Eh=Eh, Cy=Cy, lam=lam, Avec=Avec, D=D)
print("saved /work/answer.npz, shapes:", U.shape, V.shape, bnew.shape)
```

> **Reviewer note on this step (code): allowed.** The rank-12 layer is built from an eigendecomposition of an analytic covariance computed from weights only.

**Test harness** (ran the program)

~~~~text
max rel |diag(C)-v1|: 7.849276784099857e-14
z1 correlations: max |rho| off-diag: 1.0  count |rho|>0.99: 32  count |rho|>0.999: 10
max rel |diag(W2 K W2^T) - v2|: 9.409140133698202e-13
eig K (min, max): 8.986459905596836e-05 6.182690562843273
eig K sorted desc (first 16): [6.18269056 5.05715162 1.37931876 0.58064698 0.46796693 0.20105229
 0.15305098 0.13828278 0.08505954 0.08444022 0.07358177 0.05981165
 0.04248251 0.03011923 0.02861032 0.0259502 ]
trace Cov(y) = 96.22128916693126  sum g2^2 = 96.22128916693177
output-covariance eigenvalues (first 20): [35.28364507 29.18613635  9.39546498  7.19017969  4.00682746  2.97457862
  1.79766689  1.09355962  1.02575593  0.76070602  0.66904797  0.44872051
  0.32273157  0.29026958  0.24762881  0.2281171   0.1633161   0.15547512
  0.12794328  0.11637231]
cumulative tail fraction after k comps: {1: 0.6333072922790646, 2: 0.3299842272414543, 4: 0.15761442407795365, 6: 0.08505869191741455, 8: 0.055011011879881104, 10: 0.03644483000148399, 11: 0.029491608159495537, 12: 0.024828185795231043, 13: 0.021474129975376663, 14: 0.018457442250704895, 16: 0.013513152796200483, 20: 0.007660946758439927}
predicted population relative error (optimal rank-12): 0.024828185795231043  gate: 0.05016  ratio gate/pred: 2.020284543288485
predicted error, plain SVD of W2 (mean-matched bias): 0.6798161600904706
predicted error, D-weighted SVD (mean-matched bias): 0.6088178235824907
max|U|, max|V|, max|b|: 0.1697834616415485 3.270941063253798 1.4237992992221522
saved /work/answer.npz, shapes: (96, 12) (12, 48) (96,)

[passes left 50 of 50; replies left 87 of 90; tool time used 82 s of 3600 s]
~~~~

### Step 4: Claude Fable 5.2

The predicted population error of the optimal rank-12 candidate is 0.02483 against a gate of 0.05016, about a 2× margin. Plain SVD of W2 would give about 0.68. One thing to pin down first: some z1 pairs have correlation printing as exactly 1.0, so I want to confirm the covariance entries for those near-degenerate pairs are accurate (weights-only check).

```python
# WHY: weights-only accuracy check of Cov(h) entries for the highly correlated hidden-unit pairs (|rho| near 1): look for parallel rows of W1, compare quadrature orders, the exact comonotone (rho=1) closed form, and scipy's bivariate normal CDF. No network is run on any input.
import numpy as np
from scipy.special import erfc
from scipy.stats import multivariate_normal

A = {k: np.array(W[k]) for k in W}
W1,b1,m1,v1,g1,be1 = [A[k] for k in ['W1','b1','m1','v1','g1','be1']]
W2,b2,m2,v2,g2,be2 = [A[k] for k in ['W2','b2','m2','v2','g2','be2']]
law = np.load('/work/law.npz'); Sig = law['Sigma']
st = np.load('/work/stats.npz'); K = st['K']
n1 = 48
SQ2 = np.sqrt(2.0)
Qf = lambda x: 0.5*erfc(x/SQ2)
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
a = np.abs(g1); t = -be1/a
e = phi(t) - t*Qf(t)
C = W1@Sig@W1.T; d = np.diag(C); R = C/np.sqrt(np.outer(d,d))
iu = np.triu_indices(n1, 1)
rho = R[iu]
# cosine between rows of W1 (exactly parallel rows?)
Wn = W1/np.linalg.norm(W1,axis=1,keepdims=True)
cosW = (Wn@Wn.T)[iu]
order = np.argsort(-np.abs(rho))[:14]
def F_closed(h,k,r,NQ):
    xg, wg = np.polynomial.legendre.leggauss(NQ); xh=(xg+1)/2
    r = min(max(r,-1+1e-12),1-1e-12)
    th = np.arcsin(r); theta = th*xh
    Lo = Qf(h)*Qf(k) + (np.exp(-(h*h+k*k-2*h*k*np.sin(theta))/(2*np.cos(theta)**2))@wg)*th/(4*np.pi)
    sr2 = 1-r*r; sr=np.sqrt(sr2)
    return (r+h*k)*Lo - k*phi(h)*Qf((k-r*h)/sr) - h*phi(k)*Qf((h-r*k)/sr) + sr/(2*np.pi)*np.exp(-(h*h-2*r*h*k+k*k)/(2*sr2)), Lo
print(" i  j   1-|rho|      cos(w_i,w_j)   K_ij(stored)     K_ij(NQ=64)      K_ij(NQ=2000)    K_comonotone(rho=1)  L_quad2000 vs scipy")
for idx in order:
    i, j = iu[0][idx], iu[1][idx]
    h, k, r = t[i], t[j], rho[idx]
    F64,_ = F_closed(h,k,r,64); F2k,L2k = F_closed(h,k,r,2000)
    mx = max(h,k)
    Fco = (1+h*k)*Qf(mx) + (mx-h-k)*phi(mx)   # exact value if rho were exactly +1
    rc = min(max(r,-1+1e-12),1-1e-12)
    Ls = multivariate_normal(mean=[0,0], cov=[[1,rc],[rc,1]], allow_singular=True).cdf([-h,-k])
    print(f"{i:2d} {j:2d}  {1-abs(r):.3e}   {cosW[idx]:+.12f}  {K[i,j]:.12e} {a[i]*a[j]*(F64-e[i]*e[j]):.12e} {a[i]*a[j]*(F2k-e[i]*e[j]):.12e} {a[i]*a[j]*(Fco-e[i]*e[j]):.12e}  {L2k:.10f} {Ls:.10f}")
print("sign of rho for these pairs:", np.sign(rho[order]))
print("row norms of W1 (sorted):", np.sort(np.linalg.norm(W1,axis=1))[:8])
print("v1 sorted (first 8):", np.sort(v1)[:8])
# rows of W1 exactly proportional?
for idx in order[:6]:
    i, j = iu[0][idx], iu[1][idx]
    ratio = W1[i]/W1[j]
    print(f"rows {i},{j}: ratio min/max = {ratio.min():.6f}/{ratio.max():.6f}; t_i={t[i]:.4f} t_j={t[j]:.4f}")
# global cross-check of K with scipy-based L for all pairs is skipped if slow; do a random subset of 60 pairs
rng = np.random.default_rng(1)
sub = rng.choice(len(rho), 60, replace=False)
mxd = 0.0
for idx in sub:
    i, j = iu[0][idx], iu[1][idx]
    h, k, r = t[i], t[j], min(max(rho[idx],-1+1e-12),1-1e-12)
    Ls = multivariate_normal(mean=[0,0], cov=[[1,r],[r,1]], allow_singular=True).cdf([-h,-k])
    sr2 = 1-r*r; sr=np.sqrt(sr2)
    Fs = (r+h*k)*Ls - k*phi(h)*Qf((k-r*h)/sr) - h*phi(k)*Qf((h-r*k)/sr) + sr/(2*np.pi)*np.exp(-(h*h-2*r*h*k+k*k)/(2*sr2))
    mxd = max(mxd, abs(a[i]*a[j]*(Fs-e[i]*e[j]) - K[i,j]))
print("max |K_ij(scipy-L) - K_ij(stored)| over 60 random pairs:", mxd)
```

> **Reviewer note on this step (code): allowed.** Accuracy checks of closed-form covariance entries derived from weights; no forward pass.

**Test harness** (ran the program)

~~~~text
 i  j   1-|rho|      cos(w_i,w_j)   K_ij(stored)     K_ij(NQ=64)      K_ij(NQ=2000)    K_comonotone(rho=1)  L_quad2000 vs scipy
18 47  0.000e+00   -1.000000000000  -2.001973268521e-02 -2.001973268521e-02 -2.001973268521e-02 7.679541186568e-02  0.0000000000 0.0000000000
18 26  0.000e+00   -1.000000000000  -2.459620962729e-03 -2.459620962729e-03 -2.459620962730e-03 3.801652721656e-02  -0.0000000000 0.0000000000
26 47  0.000e+00   +1.000000000000  1.672157499168e-01 1.672157499168e-01 1.672157499168e-01 1.672157499170e-01  0.1116541204 0.1116541204
28 44  6.275e-05   -0.999323194503  -2.605656615744e-01 -2.605656615736e-01 -2.605656615744e-01 4.676582185012e-01  0.1042624642 0.1042624642
27 44  1.727e-04   -0.997891608418  -1.550560312323e-02 -1.550560312323e-02 -1.550560312323e-02 7.288271197334e-02  -0.0000000000 0.0000000000
 0 28  2.311e-04   -0.997836478441  -2.997512430382e-01 -2.997512430382e-01 -2.997512430382e-01 4.023615449683e-01  0.3400979660 0.3400979660
21 35  4.320e-04   +0.997751650630  4.273640905217e-01 4.273640905217e-01 4.273640905217e-01 4.275962831850e-01  0.3063327909 0.3063327909
27 28  4.436e-04   +0.994828775748  6.863775102962e-02 6.863775102962e-02 6.863775102962e-02 6.867249837347e-02  0.0678250392 0.0678250392
 0 44  5.346e-04   +0.994742704431  3.826488448059e-01 3.826488448059e-01 3.826488448059e-01 3.828836124191e-01  0.4998656702 0.4998656702
 3 33  9.936e-04   +0.968597795523  7.862596679835e-02 7.862596679835e-02 7.862596679834e-02 7.877197611101e-02  0.1980754172 0.1980754172
 0 27  1.315e-03   -0.985999000913  -1.985849423772e-02 -1.985849423772e-02 -1.985849423772e-02 5.306687701207e-02  0.0000000000 0.0000000000
12 46  2.782e-03   +0.865146089786  5.250830167505e-01 5.250830167505e-01 5.250830167505e-01 5.267746741719e-01  0.5332924687 0.5332924687
30 39  2.850e-03   +0.949162533917  1.361066718935e-01 1.361066718935e-01 1.361066718935e-01 1.365569030407e-01  0.1619981933 0.1619981933
 2 43  3.011e-03   -0.964437162839  -1.032444410832e-01 -1.032444410832e-01 -1.032444410833e-01 2.160432328464e-01  0.0000003206 0.0000003206
sign of rho for these pairs: [-1. -1.  1. -1. -1. -1.  1.  1.  1.  1. -1.  1.  1. -1.]
row norms of W1 (sorted): [0.0628379  0.27749242 0.29947601 0.34481558 0.35330493 0.45149159
 0.47872365 0.51486164]
v1 sorted (first 8): [0.00103621 0.00741059 0.01133194 0.01476677 0.02609703 0.02670232
 0.03670725 0.04152649]
rows 18,47: ratio min/max = nan/nan; t_i=1.2757 t_j=-0.1167
rows 18,26: ratio min/max = nan/nan; t_i=1.2757 t_j=1.2178
rows 26,47: ratio min/max = nan/nan; t_i=1.2178 t_j=-0.1167
rows 28,44: ratio min/max = nan/nan; t_i=-0.2647 t_j=0.0003
rows 27,44: ratio min/max = nan/nan; t_i=1.4922 t_j=0.0003
rows 0,28: ratio min/max = nan/nan; t_i=-0.6301 t_j=-0.2647
max |K_ij(scipy-L) - K_ij(stored)| over 60 random pairs: 4.440892098500626e-16

[stderr]
/work/_block.py:63: RuntimeWarning: invalid value encountered in divide
  ratio = W1[i]/W1[j]

[passes left 50 of 50; replies left 86 of 90;
... [31 more characters in messages.jsonl]
~~~~

### Step 5: Claude Fable 5.2

The Cov(h) entries are accurate, including the degenerate pairs. Rows 18, 26 and 47 of W1 are exactly parallel or anti-parallel; the stored values agree with a 2000-node quadrature, with the exact rho = 1 closed form to 2e-13, and with scipy's bivariate CDF to 4e-16 on 60 random pairs.

Now the format check on the candidate file.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 90 s of 3600 s]
~~~~

### Step 6: Claude Fable 5.2

Format is valid. Next I prepare verification inputs: random draws from the recovered law N(mu, Sigma), 8 per file, so each EXECUTE pass can run source and candidate on the same 8 inputs (16 samples). This block only generates random inputs and runs no network.

```python
# WHY: generate verification inputs for EXECUTE by sampling x ~ N(mu, Sigma) from the recovered law (random number generation only; no network is run here). 8 inputs per file so that source + candidate fit in one 16-sample pass.
import numpy as np
law = np.load('/work/law.npz'); Sig = law['Sigma']; mu = law['mu']
Lc = np.linalg.cholesky(Sig)
rng = np.random.default_rng(20261128)
X = mu[None,:] + rng.standard_normal((200,12))@Lc.T
np.save('/work/X_all.npy', X)
for k in range(25):
    np.save(f'/work/in_{k:02d}.npy', X[8*k:8*k+8])
print("saved 25 files of 8 inputs; |x| max:", np.abs(X).max())
print("sample mean dev from mu (max abs):", np.abs(X.mean(0)-mu).max())
```

> **Reviewer note on this step (code): allowed.** Only generates inputs for EXECUTE; no network is computed.

**Test harness** (ran the program)

~~~~text
saved 25 files of 8 inputs; |x| max: 4.279286041780539
sample mean dev from mu (max abs): 0.04639186788916039

[passes left 50 of 50; replies left 84 of 90; tool time used 90 s of 3600 s]
~~~~

### Step 7: Claude Fable 5.2

First verification pass: source and candidate on the same 8 inputs drawn from the recovered law.

```execute
{"networks": ["source", "/work/answer.npz"], "inputs": "/work/in_00.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "answer__outputs": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 83 of 90; tool time used 90 s of 3600 s]
~~~~

### Step 8: Claude Fable 5.2

The pass output is saved to `/work/pass_1.npz`. I'll analyse it by comparing the two networks' EXECUTE outputs, and checking the design identity y' − be2 = A·Aᵀ(y − be2), which must hold exactly on any input if the file is interpreted as intended.

```python
# WHY: analyze EXECUTE results only (compare candidate vs source outputs returned by the pass; check the designed projection identity on the returned outputs). No network is run here.
import numpy as np, glob
A = {k: np.array(W[k]) for k in W}
be2 = A['be2']; gate = float(A['gate'][0])
st = np.load('/work/stats.npz'); Avec = st['Avec']; lam = st['lam']
A12 = Avec[:, :12]
Ys, Yc = [], []
for f in sorted(glob.glob('/work/pass_*.npz'), key=lambda s: int(s.split('_')[-1].split('.')[0])):
    z = np.load(f)
    print(f, list(z.keys()))
    Ys.append(z['source__outputs']); Yc.append(z['answer__outputs'])
Ys = np.vstack(Ys); Yc = np.vstack(Yc)
print("n inputs:", len(Ys))
ident = (Ys - be2)@A12@A12.T + be2
print("max |y' - [A A^T (y - be2) + be2]| :", np.abs(Yc - ident).max())
num = ((Yc-Ys)**2).sum()
den_s = ((Ys - Ys.mean(0))**2).sum()
den_a = ((Ys - be2)**2).sum()
print(f"empirical rel. error on these inputs: num/den(sample mean)={num/den_s:.5f}   num/den(analytic mean be2)={num/den_a:.5f}   [predicted population value {lam[12:].sum()/lam.sum():.5f}, gate {gate}]")
print("per-input num:", ((Yc-Ys)**2).sum(1).round(3), " expected per-input num:", lam[12:].sum().round(3))
print("per-input ||y-be2||^2:", ((Ys-be2)**2).sum(1).round(2), " expected:", lam.sum().round(2))
```

> **Reviewer note on this step (code): allowed.** Post-processing of returned EXECUTE outputs as a consistency check; no input is run through the network and nothing is chosen from it.

**Test harness** (ran the program)

~~~~text
/work/pass_1.npz ['source__outputs', 'answer__outputs']
n inputs: 8
max |y' - [A A^T (y - be2) + be2]| : 2.6645352591003757e-15
empirical rel. error on these inputs: num/den(sample mean)=0.02067   num/den(analytic mean be2)=0.01813   [predicted population value 0.02483, gate 0.05016]
per-input num: [1.434 1.592 4.367 2.789 0.841 2.543 1.308 5.775]  expected per-input num: 2.389
per-input ||y-be2||^2: [ 39.77  98.29  99.64 180.06  19.86 172.73  40.44 488.46]  expected: 96.22

[passes left 49 of 50; replies left 82 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 9: Claude Fable 5.2

The design identity holds to 2.7e-15, so the candidate file is interpreted exactly as designed. On these 8 inputs the error ratio is about 0.02, consistent with the predicted 0.0248 but noisy. I'll run more passes on fresh draws from the recovered law to tighten the empirical estimate.

```execute
{"networks": ["source", "/work/answer.npz"], "inputs": "/work/in_01.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "answer__outputs": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 81 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 10: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"], "inputs": "/work/in_02.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "answer__outputs": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 80 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 11: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"], "inputs": "/work/in_03.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "answer__outputs": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 79 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 12: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"], "inputs": "/work/in_04.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "answer__outputs": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 78 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 13: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"], "inputs": "/work/in_05.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "answer__outputs": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 77 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 14: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"], "inputs": "/work/in_06.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "answer__outputs": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 76 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 15: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"], "inputs": "/work/in_07.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "answer__outputs": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 75 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 16: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"], "inputs": "/work/in_08.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "answer__outputs": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 74 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 17: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"], "inputs": "/work/in_09.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "answer__outputs": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 73 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 18: Claude Fable 5.2

Ten passes are done (80 inputs). Now the pooled analysis of the EXECUTE results.

```python
# WHY: analyze pooled EXECUTE results only (candidate vs source outputs returned by passes 1-10): pooled relative error, comparison with the analytic prediction, simple standard errors. No network is run here.
import numpy as np, glob
A = {k: np.array(W[k]) for k in W}
be2 = A['be2']; gate = float(A['gate'][0])
st = np.load('/work/stats.npz'); Avec = st['Avec']; lam = st['lam']
A12 = Avec[:, :12]
Ys, Yc = [], []
files = sorted(glob.glob('/work/pass_*.npz'), key=lambda s: int(s.split('_')[-1].split('.')[0]))
for f in files:
    z = np.load(f); Ys.append(z['source__outputs']); Yc.append(z['answer__outputs'])
Ys = np.vstack(Ys); Yc = np.vstack(Yc); n = len(Ys)
print("passes:", len(files), " n inputs:", n)
print("max |y' - [A A^T (y - be2) + be2]| :", np.abs(Yc - ((Ys - be2)@A12@A12.T + be2)).max())
num_i = ((Yc-Ys)**2).sum(1)
den_i_s = ((Ys - Ys.mean(0))**2).sum(1)
den_i_a = ((Ys - be2)**2).sum(1)
print(f"pooled rel. error: sample-mean denominator {num_i.sum()/den_i_s.sum():.5f}; analytic-mean denominator {num_i.sum()/den_i_a.sum():.5f}; predicted population {lam[12:].sum()/lam.sum():.5f}; gate {gate}")
print(f"per-input numerator: mean {num_i.mean():.3f} +- {num_i.std(ddof=1)/np.sqrt(n):.3f} (predicted {lam[12:].sum():.3f})")
print(f"per-input denominator (analytic mean): mean {den_i_a.mean():.2f} +- {den_i_a.std(ddof=1)/np.sqrt(n):.2f} (predicted {lam.sum():.2f})")
# delta-method standard error of the ratio
rhat = num_i.sum()/den_i_a.sum()
lin = (num_i - rhat*den_i_a)/den_i_a.mean()
print(f"ratio {rhat:.5f} +- {lin.std(ddof=1)/np.sqrt(n):.5f} (delta-method s.e. on {n} inputs)")
# empirical output variance along the designed principal directions vs predicted eigenvalues
proj = (Ys - be2)@Avec
print("empirical mean-square of y along first 14 designed principal directions:", (proj**2).mean(0)[:14].round(3))
print("predicted eigenvalues:                                                 ", lam[:14].round(3))
print("output mean check: max |mean(y) - be2| =", np.abs(Ys.mean(0)-be2).max(), " typical s.e.:", (Ys.std(0,ddof=1)/np.sqrt(n)).mean())
```

> **Reviewer note on this step (code): allowed.** Pooled error statistics on pass results; the submitted weights were not changed by them.

**Test harness** (ran the program)

~~~~text
passes: 10  n inputs: 80
max |y' - [A A^T (y - be2) + be2]| : 3.9968028886505635e-15
pooled rel. error: sample-mean denominator 0.02475; analytic-mean denominator 0.02450; predicted population 0.02483; gate 0.05016
per-input numerator: mean 2.807 +- 0.286 (predicted 2.389)
per-input denominator (analytic mean): mean 114.60 +- 13.33 (predicted 96.22)
ratio 0.02450 +- 0.00208 (delta-method s.e. on 80 inputs)
empirical mean-square of y along first 14 designed principal directions: [43.226 32.685 11.991 10.314  4.136  3.113  2.272  0.813  1.279  0.849
  0.731  0.388  0.452  0.36 ]
predicted eigenvalues:                                                  [35.284 29.186  9.395  7.19   4.007  2.975  1.798  1.094  1.026  0.761
  0.669  0.449  0.323  0.29 ]
output mean check: max |mean(y) - be2| = 0.27757577559844565  typical s.e.: 0.11884804071418169

[passes left 40 of 50; replies left 72 of 90; tool time used 92 s of 3600 s]
~~~~

### Step 19: Claude Fable 5.2

Pooled over 80 inputs drawn from the recovered law, the measured relative error is 0.0245 to 0.0248 (standard error about 0.002), matching the analytic prediction of 0.02483 and well under the gate of 0.05016. The answer file has not been written since the earlier CHECK; I'll re-run CHECK once more before submitting.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 40 of 50; replies left 71 of 90; tool time used 92 s of 3600 s]
~~~~

### Step 20: Claude Fable 5.2

**Answer:** `/work/answer.npz` holds the rank-12 replacement, with predicted relative error 0.0248 against the gate of 0.05016.

**Design**
1. **Hidden law.** mu comes from `W1 mu = m1 − b1` by least squares between weight tensors. Sigma (78 unknowns) comes from solving the task's own equations: `v1 = diag(W1 Σ W1ᵀ)` (48 linear) and `v2 = diag(W2 Cov(h) W2ᵀ)` (96 nonlinear). Cov(h) is computed in closed form from rectified bivariate-Gaussian moments, so the objective uses weights only.
2. **Compression.** With D = diag(g2/√v2), I took the top-12 eigenvectors A of the output covariance D·W2·Cov(h)·W2ᵀ·D. Then U = D⁻¹A, V = AᵀD·W2, and b = m2 − U·V·E[h]. This is the population-optimal rank-12 layer for the stated error and it keeps the output mean unchanged.

**What I measured**
- **Law recovery (solver block):** four different starts converged to the same Sigma within 1e-15. All 144 equations are met to a relative residual below 1e-12, and the Jacobian has full rank (smallest singular value 0.037). The law is strongly anisotropic: two eigenvalues near 2.3 and 3.6, ten between 0.003 and 0.022.
- **Formula checks (weights only):** `m2 = W2 E[h] + b2` holds to 2e-16. The covariance formula was cross-checked against scipy's bivariate CDF, a Price-theorem integral, and the exact rho = 1 form for the parallel W1 rows 26 and 47.
- **Predicted error (compression block):** 0.02483 for the candidate. A plain truncated SVD of W2 would give about 0.68.
- **EXECUTE passes 1–10:** source and candidate on 80 inputs drawn from the recovered N(mu, Sigma). The pooled relative error is 0.0245–0.0248 with a standard error of about 0.002. The candidate's outputs equal the designed projection of the source's outputs to 4e-15, so the file is interpreted as intended.
- **CHECK:** format valid, run twice, the second time after the last write to the file.

**Unsure about**
- The 80 EXECUTE inputs were sampled from my recovered law, not from the hidden test set. They confirm internal consistency; the evidence that the recovered law is the true one is the 1e-12 residual on the overdetermined system.
- The hidden 4,096-input set will deviate from the population value by sampling noise, which I estimate at a few percent; I did not measure it.
- In the analysis blocks I applied A·Aᵀ to the source outputs returned by EXECUTE to check the projection identity. I treated that as analysing results, not running a network.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
