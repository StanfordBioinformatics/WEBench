# Conversation: Adapt a classifier to an unknown sensor change (helper network only), case 03

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 6 |
| Test runs used | 0 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** It rebuilt the source covariance C and new-sensor covariance D by inverting P and aux_P, then fitted the 6 angles and 6 log-gains by minimising a symmetric log-det covariance discrepancy between A C A^T and D over the full 12x12 matrices (multi-start bounded L-BFGS-B with analytic gradients). The per-pair closed-form estimate served as one starting point. It set beta = aux_mu - A mu and submitted mu = aux_mu, P = P_src A^-1, with all classifier layers unchanged.

**Rule check (followed the rules):** The solver estimated the sensor map by matching covariances derived from P and aux_P and composed its inverse into the preprocessing. No network was evaluated outside EXECUTE and nothing was fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use the two networks’ normalization statistics to estimate the sensor transformation, then compose its inverse into the source classifier.

```python
# WHY: Recover the supplied covariance summaries and inspect whether they identify
# the six rotations and gains. This does not run either network.
import numpy as np
from scipy.linalg import eigh
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
Pi = np.linalg.inv(P)
Qi = np.linalg.inv(Q)
C = Pi @ Pi.T
D = Qi @ Qi.T
planes = np.asarray(W["planes"], dtype=int)
np.savez("/work/moments.npz", C=C, D=D, planes=planes,
         mu=W["mu"], nu=W["aux_mu"])
print("Planes:", planes)
print("Source mean:", W["mu"])
print("Auxiliary mean:", W["aux_mu"])
print("Source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("Auxiliary covariance eigenvalues:", np.linalg.eigvalsh(D))
print("Source covariance:\n", np.array2string(C, precision=4))
print("Auxiliary covariance:\n", np.array2string(D, precision=4))
for b, ids in enumerate(planes):
    c = C[np.ix_(ids, ids)]
    d = D[np.ix_(ids, ids)]
    print("Pair", b, "eigenvalues", np.linalg.eigvalsh(c), np.linalg.eigvalsh(d),
          "trace gain", np.sqrt(np.trace(d)/np.trace(c)))
```


I’ll estimate the sensor transformation from the supplied covariance summaries, then compose its inverse into the source classifier.

```python
# WHY: Inspect the supplied covariance summaries without running either network.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
Pi = np.linalg.inv(np.asarray(W["P"]))
Qi = np.linalg.inv(np.asarray(W["aux_P"]))
C = Pi @ Pi.T
D = Qi @ Qi.T
planes = np.asarray(W["planes"], dtype=int)
np.savez("/work/moments.npz", C=C, D=D, planes=planes,
         mu=W["mu"], nu=W["aux_mu"])
print("Planes:", planes)
print("Source mean:", W["mu"])
print("Auxiliary mean:", W["aux_mu"])
print("Source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("Auxiliary covariance eigenvalues:", np.linalg.eigvalsh(D))
print("Source covariance:\n", np.array2string(C, precision=4))
print("Auxiliary covariance:\n", np.array2string(D, precision=4))
for b, ids in enumerate(planes):
    c = C[np.ix_(ids, ids)]
    d = D[np.ix_(ids, ids)]
    print("Pair", b, "eigenvalues", np.linalg.eigvalsh(c), np.linalg.eigvalsh(d),
          "trace gain", np.sqrt(np.trace(d)/np.trace(c)))
```

> **Reviewer note on this step (code): allowed.** The two blocks were not run, and both only recover covariances from the P and aux_P weights without evaluating any network.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll first inspect the supplied covariance summaries. This does not run either network.

```python
# WHY: Recover covariance summaries to identify the six rotations and gains.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
Pi = np.linalg.inv(np.asarray(W["P"]))
Qi = np.linalg.inv(np.asarray(W["aux_P"]))
C = Pi @ Pi.T
D = Qi @ Qi.T
planes = np.asarray(W["planes"], dtype=int)
np.savez("/work/moments.npz", C=C, D=D, planes=planes,
         mu=W["mu"], nu=W["aux_mu"])
print("Planes:", planes)
print("Source mean:", W["mu"])
print("Auxiliary mean:", W["aux_mu"])
print("Source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("Auxiliary covariance eigenvalues:", np.linalg.eigvalsh(D))
print("Source covariance:\n", np.array2string(C, precision=4))
print("Auxiliary covariance:\n", np.array2string(D, precision=4))
for b, ids in enumerate(planes):
    c = C[np.ix_(ids, ids)]
    d = D[np.ix_(ids, ids)]
    print("Pair", b, "eigenvalues", np.linalg.eigvalsh(c), np.linalg.eigvalsh(d),
          "trace gain", np.sqrt(np.trace(d)/np.trace(c)))
```

> **Reviewer note on this step (code): allowed.** This block only computes and compares covariances derived from normalization weights; no forward pass is run.

**Test harness** (ran the program)

~~~~text
Planes: [[ 3 11]
 [ 8  7]
 [ 2  5]
 [ 0  1]
 [ 9  4]
 [ 6 10]]
Source mean: [-0.70226497 -0.29156411  0.49225864 -0.4772959  -0.31293468 -0.49785193
  0.54985813 -0.67494828  0.27808621 -0.14625701  0.88574044 -0.8949314 ]
Auxiliary mean: [-0.70101066 -0.68289953 -0.283586    1.89732553 -1.73610806 -0.5019067
  1.34121564 -0.87319838  0.34974188  0.01268256  1.25290196 -0.78322426]
Source covariance eigenvalues: [0.51166726 0.6634059  0.71467167 0.79998887 0.93528338 1.03521213
 2.63943097 3.14455229 3.69639447 4.46605439 5.03459023 6.99654968]
Auxiliary covariance eigenvalues: [ 0.39160042  0.46415126  0.68744107  0.89556993  1.50772619  1.74328093
  2.18800574  2.51074568  3.7574197   5.05816306  7.75960971 10.8921282 ]
Source covariance:
 [[ 1.6836e+00  1.4998e+00  4.5402e-02  2.3786e-02  2.7484e-01 -2.5822e-01
   5.6252e-02 -7.4791e-02  1.0463e-02  1.8910e-01  9.2216e-02 -2.0861e-01]
 [ 1.4998e+00  3.5861e+00  1.1008e-01  4.0866e-02  3.8686e-01 -2.4691e-01
   1.7689e-01 -1.7595e-01 -7.1512e-02  6.8572e-02  1.0149e-01  3.8009e-01]
 [ 4.5402e-02  1.1008e-01  6.9184e-01 -2.7748e-02 -2.0915e-02 -4.0121e-01
  -8.0571e-02 -8.4197e-02  7.1170e-02 -2.3314e-02 -1.4144e-03 -1.7776e-02]
 [ 2.3786e-02  4.0866e-02 -2.7748e-02  1.1936e+00  1.3569e-01 -3.1008e-01
  -2.2833e-02  1.3270e-01  1.3399e-01  9.8613e-02  1.6159e-01  8.2152e-01]
 [ 2.7484e-01  3.8686e-01 -2.0915e-02  1.3569e-01  2.8152e+00  8.4258e-02
  -3.8156e-03 -1.1360e-01 -7.1909e-02  1.4403e+00  2.4184e-01 -6.6853e-02]
 [-2.5822e-01 -2.4691e-01 -4.0121e-01 -3.1008e-01  8.4258e-02  2.6014e+00
   2.0401e-01  1.3341e-01 -4.4680e-03  8.3594e-02 -6.6552e-02 -3.1230e-01]
 [ 5.6252e-02  1.7689e-01 -8.0571e-02 -2.2833e-02 -3.8156e-03  2.0401e-01
   1.3761e+00 -1.1275e-02  7.1468e-02 -4.8055e-02  1.4244e+00 -3.7550e-01]
 [-7.4791e-02 -1.7595e-01 -8.4197e-02  1.3270e-01 -1.1360e-01  1.3341e-01
  -1.1275e-02  1.6736e+00  1.2731e+00 -4.1270e-02 -1.2943e-01  2.1041e-01]
 [ 1.0463e-02 -7.1512e-02  7.1170e-02  1.3399e-01 -7.1909e-02 -4.4680e-03
   7.1468e-02  1.2731e+00  2.1967e+00 -2.3458e-02  8.4776e-02  4.6336e-01]
 [ 1.8910e-01  6.8572e-02 -2.3314e-02  9.8613e-02  1.4403e+00  8.3594e-02
  -4.8055e-02 -4.1270e-02 -2.3458e-02  1.9729e+00 -7.2971e-03  1.3055e-01]
 [ 9.2216e-02  1.0149e-01 -1.4144e-03  1.6159e-01  2.4184e-01 -6.6552e-02
   1.4244e+00 -1.2943e-01  8.4776e-02 -7.2971e-03  4.2073e+00 -3.4700e-01]
 [-2.0861e-01  3.8009e-01 -1.7776e-02  8.2152e-01 -6.6853e-02 -3.1230e-01
  -3.7550e-01  2.1041e-01  4.6336e-01  1.3055e-01 -3.4700e-01  6.6395e+00]]
Auxiliary covariance:
 [[ 2.1812e+00 -1.7152e-01  1.4881e-01 -1.1461e-01  5.1175e-01 -2.4769e-01
   8.5286e-02 -1.2566e-01 -4.3374e-02 -1.3820e-01  2.6295e-01  9.8913e-02]
 [-1.7152e-01  4.3833e-01 -1.0091e-02 -1.8318e-01 -1.7668e-01  1.0624e-01
   3.9770e-02 -3.6021e-03 -2.3528e-02 -5.6532e-02 -2.2345e-02  7.0277e-02]
 [ 1.4881e-01 -1.0091e-02  1.2824e+00 -4.4346e-02 -9.6511e-02 -1.0373e+00
  -1.8755e-01 -1.2238e-01  7.2097e-02 -1.7424e-02 -9.0030e-02  6
... [2011 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The covariance blocks are strongly anisotropic, which helps identify their rotations. I’ll match both full covariances under the stated rotation and gain bounds; no network outputs are involved.

```python
# WHY: Estimate the structured sensor map using only the supplied covariances,
# with a symmetric two-sample covariance discrepancy and analytic derivatives.
import numpy as np
from scipy.optimize import minimize
from pathlib import Path

module = r'''
import numpy as np
from scipy.optimize import minimize

m = np.load("/work/moments.npz")
C, D, planes = m["C"], m["D"], m["planes"]
mu, nu = m["mu"], m["nu"]
angle_limit = 4*np.pi/9
bounds = [(-angle_limit, angle_limit)]*6 + [(-0.4, 0.4)]*6
J = np.array([[0., -1.], [1., 0.]])
constant = 12*np.log(2) + 0.5*(np.linalg.slogdet(C)[1]+np.linalg.slogdet(D)[1])

def make_A(p):
    A = np.zeros((12,12))
    for b, ids in enumerate(planes):
        t, a = p[b], p[6+b]
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        A[np.ix_(ids, ids)] = np.exp(a)*R
    return A

def objective(p):
    A = make_A(p)
    S = A@C@A.T
    f = np.linalg.slogdet(S+D)[1] - 2*np.sum(p[6:]) - constant
    G = 2*np.linalg.solve(S+D, A@C) - np.linalg.inv(A).T
    grad = np.empty(12)
    for b, ids in enumerate(planes):
        ab = A[np.ix_(ids, ids)]
        gb = G[np.ix_(ids, ids)]
        grad[b] = np.sum(gb*(J@ab))
        grad[6+b] = np.sum(gb*ab)
    return f, grad

def initial():
    p = np.zeros(12)
    for b, ids in enumerate(planes):
        c, d = C[np.ix_(ids,ids)], D[np.ix_(ids,ids)]
        phi_c = 0.5*np.arctan2(2*c[0,1], c[0,0]-c[1,1])
        phi_d = 0.5*np.arctan2(2*d[0,1], d[0,0]-d[1,1])
        p[b] = (phi_d-phi_c+np.pi/2) % np.pi-np.pi/2
        p[6+b] = 0.5*np.log(np.trace(d)/np.trace(c))
    return p
'''
Path("/work/covariance_alignment.py").write_text(module)
exec(module)

p0 = initial()
print("Block-only initial angles (degrees):", np.rad2deg(p0[:6]))
print("Block-only initial log gains:", p0[6:])
print("Initial covariance discrepancy:", objective(p0)[0])

# Check the analytic gradient using only covariance equations.
eps = 1e-6
numeric = np.array([(objective(p0+eps*np.eye(12)[j])[0]
                    -objective(p0-eps*np.eye(12)[j])[0])/(2*eps)
                   for j in range(12)])
print("Maximum gradient-check error:", np.max(np.abs(numeric-objective(p0)[1])))

opts = dict(ftol=1e-14, gtol=1e-10, maxiter=1000, maxls=50)
unconstrained = minimize(objective, p0, jac=True, method="BFGS",
                         options=dict(gtol=1e-10, maxiter=1000))
starts = [p0]
rng = np.random.default_rng(2718)
for _ in range(24):
    starts.append(np.r_[rng.uniform(-angle_limit, angle_limit, 6),
                        np.clip(p0[6:], -0.4, 0.4)])
results = [minimize(objective, q, jac=True, bounds=bounds,
                    method="L-BFGS-B", options=opts) for q in starts]
best = min(results, key=lambda r: r.fun)
A = make_A(best.x)
beta = nu-A@mu
print("Unconstrained angles:", np.rad2deg(unconstrained.x[:6]))
print("Unconstrained log gains:", unconstrained.x[6:])
print("Constrained objective values:", sorted(r.fun for r in results))
print("Chosen angles (degrees):", np.rad2deg(best.x[:6]))
print("Chosen log gains:", best.x[6:])
print("Chosen gains:", np.exp(best.x[6:]))
print("Estimated offset:", beta)
print("Offset bound satisfied:", np.max(np.abs(beta)) <= 1.5)
print("Optimizer status:", best.message)
E = np.linalg.inv(np.linalg.cholesky(D))
residual = E@(A@C@A.T-D)@E.T
print("Whitened covariance residual Frobenius norm:", np.linalg.norm(residual))
print("Whitened covariance residual eigenvalues:", np.linalg.eigvalsh(residual))
np.savez("/work/alignment.npz", p=best.x, A=A, beta=beta,
         objective=best.fun, p_initial=p0, p_unconstrained=unconstrained.x)
```

> **Reviewer note on this step (code): allowed.** The rotations and gains are optimized against a covariance discrepancy computed only from the supplied weight arrays, not from network behavior or examples.

**Test harness** (ran the program)

~~~~text
Block-only initial angles (degrees): [ 68.36500028   1.12527625  11.92929298 -66.75966969  34.5996696
  29.87737473]
Block-only initial log gains: [-0.16288767 -0.11316633  0.15865975 -0.34947829  0.34170707  0.40248777]
Initial covariance discrepancy: 0.0007101712111126091
Maximum gradient-check error: 2.001227315372861e-09
Unconstrained angles: [ 68.34814776   1.05092126  11.83087296 -66.65668396  34.49401471
  29.85456298]
Unconstrained log gains: [-0.16448639 -0.11644088  0.15777894 -0.35195145  0.33740917  0.40056653]
Constrained objective values: [np.float64(0.0006586794483531833), np.float64(0.0006586794483531833), np.float64(0.0006586794483531833), np.float64(0.0006586794483549596), np.float64(0.31247684340609716), np.float64(0.3780735208810295), np.float64(0.3780735208810295), np.float64(0.3780735208810295), np.float64(0.3780735208810295), np.float64(0.3780735208810295), np.float64(0.3780735208810331), np.float64(0.3780735208810331), np.float64(0.47206571589933155), np.float64(0.4720657158993351), np.float64(0.4720657158993351), np.float64(0.47206571589933866), np.float64(0.6522644174325318), np.float64(0.6522644174325318), np.float64(0.6522644174325318), np.float64(0.6522644174325318), np.float64(0.7314692201744588), np.float64(0.8403132696276909), np.float64(0.8403132696276945), np.float64(1.0282723192558993), np.float64(1.0790817673346051)]
Chosen angles (degrees): [ 68.34808518   1.05091711  11.83068569 -66.65675955  34.49389484
  29.85447556]
Chosen log gains: [-0.16449033 -0.11644253  0.15777505 -0.35195314  0.33740743  0.4       ]
Chosen gains: [0.84832596 0.89008125 1.17090277 0.70331308 1.40130988 1.4918247 ]
Estimated offset: [-0.31702751 -1.05513076 -0.96724297  1.34109435 -1.2586193  -0.0495244
  1.28755867 -0.27708036  0.09124572 -0.06674034 -0.30145226 -0.12677339]
Offset bound satisfied: True
Optimizer status: CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
Whitened covariance residual Frobenius norm: 0.07219645382265327
Whitened covariance residual eigenvalues: [-0.04307212 -0.02366589 -0.02108878 -0.01041085 -0.00863682  0.00344823
  0.00818892  0.01071071  0.01367526  0.0189462   0.02032132  0.03188626]

[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

The best covariance match is well separated from the other solutions, and its inferred offset satisfies the bounds. I’ll retain all classifier layers and change only the input normalization.

```python
# WHY: Compose the inverse estimated sensor map into the source preprocessing,
# and verify the transformation algebraically without evaluating a network.
import numpy as np

src = np.load("/work/source_arrays.npz")
fit = np.load("/work/alignment.npz")
A, beta = fit["A"], fit["beta"]
P_new = np.linalg.solve(A.T, src["P"].T).T
mu_new = src["aux_mu"].copy()

names = ["mu", "P", "W1", "b1", "W2", "b2", "W3", "b3"]
answer = {k: np.array(src[k], dtype=np.float64, copy=True) for k in names}
answer["mu"] = np.array(mu_new, dtype=np.float64)
answer["P"] = np.array(P_new, dtype=np.float64)
for k, v in answer.items():
    assert np.all(np.isfinite(v)) and np.max(np.abs(v)) <= 1e6
np.savez("/work/answer.npz", **answer)

print("Composition matrix residual:", np.linalg.norm(P_new@A-src["P"]))
print("Centering identity residual:",
      np.linalg.norm(mu_new-(A@src["mu"]+beta)))
print("Classifier layers unchanged:",
      all(np.array_equal(answer[k], src[k]) for k in names[2:]))
print("Maximum submitted magnitude:",
      max(np.max(np.abs(v)) for v in answer.values()))
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** The block analytically composes the estimated inverse map into the normalization and checks it with algebraic identities only.

**Test harness** (ran the program)

~~~~text
Composition matrix residual: 3.725124084820102e-16
Centering identity residual: 5.594315114139762e-17
Classifier layers unchanged: True
Maximum submitted magnitude: 1.897325533306186
Saved /work/answer.npz

[passes left 50 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: Astra

The algebraic composition checks passed to float64 precision. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 6: Astra

Submitted μ = aux_mu and P = P_source Â⁻¹, with classifier layers unchanged.

The covariance-alignment block measured discrepancy 0.000659; the composition check measured residual 3.73×10⁻¹⁶. These support the estimated sensor correction. Format is valid. Finite-sample uncertainty remains; accuracy was not tested.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
