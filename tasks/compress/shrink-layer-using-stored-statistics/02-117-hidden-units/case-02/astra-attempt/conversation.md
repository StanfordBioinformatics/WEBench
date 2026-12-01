# Conversation: Shrink a layer using its stored statistics (117 hidden units), case 02

| | |
|---|---|
| Task | [Shrink a layer using its stored statistics](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Recovered mu and Sigma by linear least squares on the first-layer moment equations (m1-b1 = W1 mu; v1 = quadratic in Sigma entries). It then computed the exact rectified-Gaussian hidden mean and covariance (bivariate-normal integrals by quadrature) and checked them against m2/v2. It took the top-12 eigenvectors P of the normalized output covariance M Σh M^T, set U = P/scale, V = P^T M, and chose b to preserve the mean.

**Rule check (followed the rules):** The solver recovered the Gaussian law from the normalisation constants by least squares on weight tensors and built the rank-12 layer from analytic moments plus an eigendecomposition. It used no EXECUTE passes, ran no forward pass outside EXECUTE and did no fitting to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll recover the Gaussian moments from the normalization constants, then use analytic ReLU moments to construct a covariance-weighted rank-12 approximation. This uses weights only, without evaluating inputs or fitting examples.

```python
# WHY: Inspect the supplied weights and recover Gaussian parameters from their exact moment equations.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()))

A = np.asarray(W["W1"])
d = A.shape[1]
mu, _, rank_mu, _ = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
pairs = [(i, j) for i in range(d) for j in range(i, d)]
Q = np.column_stack([A[:, i] * A[:, j] * (1.0 if i == j else 2.0)
                     for i, j in pairs])
s, _, rank_cov, sv = np.linalg.lstsq(Q, W["v1"], rcond=None)
Sigma = np.zeros((d, d))
for value, (i, j) in zip(s, pairs):
    Sigma[i, j] = Sigma[j, i] = value

print("Mean equation rank:", rank_mu)
print("Mean equation residual:", np.linalg.norm(A @ mu + W["b1"] - W["m1"]))
print("Covariance equation rank:", rank_cov, "condition:", sv[0] / sv[-1])
print("Relative variance residual:", np.linalg.norm(Q @ s - W["v1"]) / np.linalg.norm(W["v1"]))
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
print("mu:", mu)
print("rank and gate:", W["rank"], W["gate"])
np.savez("/work/gaussian.npz", mu=mu, Sigma=Sigma)
```


The block above inspects the weights and recovers the Gaussian moments without running the network.

> **Reviewer note on this step (code): allowed.** Recovers mu and Sigma by solving exact moment equations between supplied weight tensors (W1, b1, m1, v1); no network is run on any input and no behavior data is used.

**Test harness** (ran the program)

~~~~text
W1 (117, 12) float64 range -1.654306953798699 1.8336296489062154
b1 (117,) float64 range -2.656755036968134 2.433775062870439
m1 (117,) float64 range -4.149315636511026 2.8549111818159223
v1 (117,) float64 range 0.006393493257469817 2.7604839970014283
g1 (117,) float64 range 0.6003220879228804 1.3945704014060898
be1 (117,) float64 range -1.812120550076079 0.8041230817793553
W2 (96, 117) float64 range -0.7078427362796414 0.6878893424916106
b2 (96,) float64 range -1.5801461977304856 1.1977185026106387
m2 (96,) float64 range -1.5952398712953602 1.5054562735018655
v2 (96,) float64 range 0.04365553692454612 0.9321791133377874
g2 (96,) float64 range 0.6065002712132326 1.3973644037094037
be2 (96,) float64 range -1.1703026633174862 1.3718692811401427
rank (1,) float64 range 12.0 12.0
gate (1,) float64 range 0.1281 0.1281
Mean equation rank: 12
Mean equation residual: 5.73531479033577e-14
Covariance equation rank: 78 condition: 51.35705990718551
Relative variance residual: 4.858908389372336e-15
Sigma eigenvalues: [3.31773012e-03 4.18944663e-03 8.31819235e-03 1.40639486e-02
 1.77474006e-02 1.79719620e-02 2.17689880e-02 2.30173759e-02
 2.53377406e-02 2.54680244e-02 3.61159435e+00 3.76168145e+00]
mu: [ 1.30695140e+00 -4.60672842e-01  9.60275558e-01 -1.33632334e+00
 -1.72866187e+00  1.60284780e+00 -1.21395271e-03 -6.42147579e-01
 -4.39305093e-01 -9.54385748e-01 -2.15909346e+00 -5.94304601e-02]
rank and gate: [12.] [0.1281]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The moment equations recover a positive-definite covariance with a relative residual of \(4.9\times10^{-15}\). Next I’ll compute the analytic hidden covariance and retain the 12 largest output-covariance directions.

```python
# WHY: Compute analytic Gaussian-ReLU moments and construct the optimal population-L2 rank-12 projection using weights only.
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad

data = np.load("/work/gaussian.npz")
Sigma = data["Sigma"]
A = W["W1"]
scale = W["g1"] / np.sqrt(W["v1"])
pre_cov = (scale[:, None] * (A @ Sigma @ A.T)) * scale[None, :]
sd = np.sqrt(np.diag(pre_cov))
mean = W["be1"]
alpha = mean / sd
phi = np.exp(-0.5 * alpha**2) / np.sqrt(2.0 * np.pi)
Phi = ndtr(alpha)
hidden_mean = sd * phi + mean * Phi
R = pre_cov / np.outer(sd, sd)
R = np.clip((R + R.T) / 2.0, -1.0, 1.0)

n = len(mean)
hidden_cov = np.empty((n, n), dtype=np.float64)
diag_second = (sd**2 + mean**2) * Phi + mean * sd * phi
np.fill_diagonal(hidden_cov, diag_second - hidden_mean**2)
max_quad_error = 0.0

for i in range(n):
    for j in range(i):
        a, b, rho = float(alpha[i]), float(alpha[j]), float(R[i, j])
        theta = np.arcsin(rho)
        def integrand(t):
            st, ct = np.sin(t), np.cos(t)
            return np.exp(-(a*a + b*b - 2.0*a*b*st) / (2.0*ct*ct)) / (2.0*np.pi)
        integral, err = quad(integrand, 0.0, theta,
                             epsabs=2e-13, epsrel=2e-13, limit=150)
        max_quad_error = max(max_quad_error, err)
        prob = Phi[i] * Phi[j] + integral
        c = np.sqrt(1.0 - rho*rho)
        density = np.exp(-(a*a + b*b - 2.0*rho*a*b) /
                         (2.0*c*c)) / (2.0*np.pi*c)
        second_standard = (
            (a*b + rho) * prob
            + a * phi[j] * ndtr((a-rho*b)/c)
            + b * phi[i] * ndtr((b-rho*a)/c)
            + c*c * density
        )
        cov = sd[i] * sd[j] * second_standard - hidden_mean[i] * hidden_mean[j]
        hidden_cov[i, j] = hidden_cov[j, i] = cov

second_mean = W["W2"] @ hidden_mean + W["b2"]
second_variance = np.einsum("ij,jk,ik->i", W["W2"], hidden_cov, W["W2"])
print("Maximum correlation off diagonal:",
      np.max(np.abs(R - np.eye(n))))
print("Maximum quadrature error estimate:", max_quad_error)
print("Hidden covariance eigenvalue range:",
      np.linalg.eigvalsh(hidden_cov)[[0, -1]])
print("m2 maximum absolute discrepancy:", np.max(np.abs(second_mean-W["m2"])))
print("v2 maximum relative discrepancy:",
      np.max(np.abs(second_variance-W["v2"]) / W["v2"]))

output_scale = W["g2"] / np.sqrt(W["v2"])
M = output_scale[:, None] * W["W2"]
output_cov = M @ hidden_cov @ M.T
output_cov = (output_cov + output_cov.T) / 2.0
eigenvalues, eigenvectors = np.linalg.eigh(output_cov)
order = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:, order]
r = int(W["rank"][0])
P = eigenvectors[:, :r]
U = P / output_scale[:, None]
V = P.T @ M
bias = W["b2"] + (W["W2"] - U @ V) @ hidden_mean
np.savez("/work/answer.npz",
         U=np.asarray(U, dtype=np.float64),
         V=np.asarray(V, dtype=np.float64),
         b=np.asarray(bias, dtype=np.float64))
np.savez("/work/analytic_moments.npz",
         hidden_mean=hidden_mean, hidden_cov=hidden_cov,
         output_cov=output_cov, eigenvalues=eigenvalues)

print("Leading 24 output-covariance eigenvalues:", eigenvalues[:24])
print("Total output variance:", np.trace(output_cov))
print("Population relative squared error:",
      eigenvalues[r:].sum() / eigenvalues.sum())
print("Gate:", float(W["gate"][0]))
print("Largest submitted magnitudes:",
      np.max(np.abs(U)), np.max(np.abs(V)), np.max(np.abs(bias)))
```

> **Reviewer note on this step (code): allowed.** Analytic Gaussian-ReLU moments and an eigendecomposition built from weight-derived quantities give the rank-12 factors; no forward pass on a concrete input and no fitting to behavior.

**Test harness** (ran the program)

~~~~text
Maximum correlation off diagonal: 0.9964069398115845
Maximum quadrature error estimate: 1.9915732312963538e-13
Hidden covariance eigenvalue range: [1.93202396e-04 8.92301179e+00]
m2 maximum absolute discrepancy: 6.994405055138486e-15
v2 maximum relative discrepancy: 5.756423167067245e-14
Leading 24 output-covariance eigenvalues: [28.77402661 25.07984265 15.16204249  8.37136261  5.60998294  3.49609986
  2.69183586  1.869366    1.39224666  1.21781459  1.12494446  0.83225855
  0.75181308  0.60631454  0.57630037  0.4802145   0.39958631  0.36630479
  0.2872468   0.26479753  0.24653934  0.23186688  0.18948829  0.18197957]
Total output variance: 102.14084654573259
Population relative squared error: 0.0638238616825096
Gate: 0.1281
Largest submitted magnitudes: 0.1519783159265054 1.7340006408369555 1.5576412232482928

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

The analytic population error is **0.063824**, below the **0.1281** gate. Computed second-layer moments match the supplied constants to numerical precision. No inputs or hidden-test behavior were evaluated.

```check
{"file": "/work/answer.npz"}
```

> **Reviewer note on this step (text): allowed.** Restates an analytic population quantity derived from the weights, not from any network evaluation.

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

Saved a rank-12 covariance projection with mean-preserving bias. The analytic-moments block computed population error **0.063824**, comfortably below **0.1281**. CHECK passed; the fixed hidden-set error remains untested.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
