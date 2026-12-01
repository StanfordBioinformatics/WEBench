# Conversation: Adapt a classifier to an unknown sensor change (8 readings), case 10

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 8 |
| Test runs used | 0 of 50 |
| Thinking time | 23 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From the 8 readings' mean and scatter plus the source covariance C=P^-2 and mu, it built a Bayesian posterior over each pair's (theta, log-gain, beta) on quadrature grids under a Gaussian likelihood with uniform priors (reply 4), then reweighted joint Sobol samples by importance weights that use cross-pair covariance terms (reply 5). From posterior moments it computed the MMSE linear map L = C E[A]^T V'^-1 and the posterior predictive mean m'. It submitted mu'=m', P'=P L, with W1..b3 unchanged.

**Rule check (followed the rules):** The solver estimated the sensor transform from moments of the supplied deploy_x and the source covariance, then folded an affine correction into mu and P. No network was evaluated and no fitting to network behavior occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the source moments and deployment summary statistics first, without evaluating the network.

```python
# WHY: Inspect supplied weights, source covariance, and deployment moments; no network is run.
import numpy as np
from pathlib import Path
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()), "norm", float(np.linalg.norm(a)))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.solve(P, np.linalg.solve(P, np.eye(12)).T)
D = np.asarray(W["deploy_x"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("planes", W["planes"])
print("source mean", mu)
print("source covariance eigenvalues", np.linalg.eigvalsh(C))
print("source covariance", C)
print("deployment mean", D.mean(axis=0))
print("deployment covariance eigenvalues", np.linalg.eigvalsh(np.cov(D, rowvar=False, bias=True)))
print("deployment readings", D)
np.savez("/work/source.npz", **{k: W[k] for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz", planes=W["planes"], deploy_x=D, C=C)
```


I’ll inspect source moments and deployment summary statistics without evaluating the network.

```python
# WHY: Inspect weights and sensor summary statistics; no network is run.
import numpy as np
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()), "norm", float(np.linalg.norm(a)))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
Q = np.linalg.inv(P)
C = Q @ Q.T
D = np.asarray(W["deploy_x"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("planes", W["planes"])
print("source mean", mu)
print("source covariance eigenvalues", np.linalg.eigvalsh(C))
print("source covariance", C)
print("deployment mean", D.mean(axis=0))
print("deployment covariance eigenvalues", np.linalg.eigvalsh(np.cov(D, rowvar=False, bias=True)))
print("deployment readings", D)
np.savez("/work/source.npz", **{k: W[k] for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz", planes=W["planes"], deploy_x=D, C=C)
```

> **Reviewer note on this step (code): allowed.** Two blocks in one reply, not run; both only compute weight statistics and deploy_x moments.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect source moments and deployment summary statistics without evaluating the network.

```python
# WHY: Inspect weights and sensor summary statistics; no network is run.
import numpy as np
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()), "norm", float(np.linalg.norm(a)))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
Q = np.linalg.inv(P)
C = Q @ Q.T
D = np.asarray(W["deploy_x"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("planes", W["planes"])
print("source mean", mu)
print("source covariance eigenvalues", np.linalg.eigvalsh(C))
print("source covariance", C)
print("deployment mean", D.mean(axis=0))
print("deployment covariance eigenvalues", np.linalg.eigvalsh(np.cov(D, rowvar=False, bias=True)))
print("deployment readings", D)
np.savez("/work/source.npz", **{k: W[k] for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz", planes=W["planes"], deploy_x=D, C=C)
```

> **Reviewer note on this step (code): allowed.** Computes weight ranges, source covariance and deploy_x moments; no network is run.

**Test harness** (ran the program)

~~~~text
keys: ['mu', 'P', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'planes', 'deploy_x']
mu (12,) range -0.7918321196846185 0.8594689152080961 norm 1.8080414574582528
P (12, 12) range -0.1906840106293758 1.069989108206998 norm 2.6942124794342597
W1 (32, 12) range -1.0417103281937912 1.0566325610559828 norm 8.286848131045257
b1 (32,) range -0.8992210043232342 0.6837124932889153 norm 2.386525205064865
W2 (64, 32) range -0.986397710380702 1.0228057218167326 norm 16.07523853190432
b2 (64,) range -0.515711532144348 0.5599345665947231 norm 1.9565580570397307
W3 (8, 64) range -1.120650776902252 1.1144306960212038 norm 11.000717259906756
b3 (8,) range -0.2815443471606043 0.15043401373320292 norm 0.3796857281805704
planes (6, 2) range 0.0 11.0 norm 22.494443758403985
deploy_x (8, 12) range -8.069640224697862 4.450808937342296 norm 18.51081634558382
planes [[ 3.  2.]
 [ 9.  1.]
 [ 4. 10.]
 [ 6.  5.]
 [ 0.  7.]
 [11.  8.]]
source mean [ 0.5022  -0.03755 -0.15247 -0.04344 -0.50913 -0.79183  0.85947  0.24871  0.33766 -0.74575 -0.66668 -0.43461]
source covariance eigenvalues [0.79684 0.85624 0.8798  1.03442 1.09304 1.23075 3.70266 5.17372 6.15717 7.35619 7.57041 8.97844]
source covariance [[ 3.55839 -0.19503 -0.0587  -0.02331  0.22954  0.19376 -0.03729 -3.18078  0.02461  0.07918 -0.22027  0.17506]
 [-0.19503  5.9675  -0.20803  0.08396 -0.7636   0.17445 -0.0495   0.36028 -0.05166  1.87047  0.46785  0.0902 ]
 [-0.0587  -0.20803  0.90532 -0.15448 -0.15445 -0.04154 -0.03962  0.06634 -0.27485 -0.05567  0.08347 -0.00662]
 [-0.02331  0.08396 -0.15448  3.76651 -0.04799  0.04339  0.14369  0.13602  0.32641  0.24466 -0.0413  -0.17572]
 [ 0.22954 -0.7636  -0.15445 -0.04799  6.57839 -0.11371 -0.49061  0.27103  0.10921 -0.25945 -3.1633  -0.02071]
 [ 0.19376  0.17445 -0.04154  0.04339 -0.11371  0.93446  0.02823 -0.06826  0.22889  0.01217  0.12723 -0.00425]
 [-0.03729 -0.0495  -0.03962  0.14369 -0.49061  0.02823  7.34373  0.124   -0.17417 -0.24146  0.10103  0.09788]
 [-3.18078  0.36028  0.06634  0.13602  0.27103 -0.06826  0.124    4.88152 -0.04456 -0.07371 -0.06446 -0.26057]
 [ 0.02461 -0.05166 -0.27485  0.32641  0.10921  0.22889 -0.17417 -0.04456  5.07363 -0.08864 -0.10029  0.05214]
 [ 0.07918  1.87047 -0.05567  0.24466 -0.25945  0.01217 -0.24146 -0.07371 -0.08864  1.85427  0.11056 -0.04149]
 [-0.22027  0.46785  0.08347 -0.0413  -3.1633   0.12723  0.10103 -0.06446 -0.10029  0.11056  3.02106  0.09768]
 [ 0.17506  0.0902  -0.00662 -0.17572 -0.02071 -0.00425  0.09788 -0.26057  0.05214 -0.04149  0.09768  0.94491]]
deployment mean [ 1.65621 -0.92339  0.51913 -1.48908  0.2483   0.06847  1.21483 -0.25296 -0.1207  -1.58115 -2.12901  0.03604]
deployment covariance eigenvalues [-0.      -0.      -0.       0.       0.       0.11765  0.56345  0.99601  2.36649  3.13817  5.64251 15.26974]
deployment readings [[ 1.88858 -2.50807  1.62873 -2.38123  3.18588 -0.2762  -0.3816  -0.55795 -4.11903 -0.33973 -8.06964  0.17047]
 [ 1.93636 -0.86471  0.39368 -2.10202  1.44691 -1.03034  0.42326  0.7192   3.23871 -3
... [769 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The source covariance is strongly anisotropic within the stated pairs. I’ll measure those axes and the network’s weight sensitivity to them to assess what calibration the eight readings can support.

```python
# WHY: Compare pairwise sensor moments and weight-derived sensitivities, without computing activations or outputs.
import numpy as np
S = np.load("/work/source.npz")
E = np.load("/work/evidence.npz")
C = E["C"]
D = E["deploy_x"]
V = np.cov(D, rowvar=False, bias=False)
planes = E["planes"].astype(int)
B = S["W1"] @ S["P"]
L = (S["W3"] - S["W3"].mean(axis=0)) @ S["W2"] @ B
np.set_printoptions(precision=5, suppress=True, linewidth=160)
for b, ix in enumerate(planes):
    cs = C[np.ix_(ix, ix)]
    vs = V[np.ix_(ix, ix)]
    e, u = np.linalg.eigh(cs)
    f, v = np.linalg.eigh(vs)
    angle = np.arctan2(v[1,1], v[0,1]) - np.arctan2(u[1,1], u[0,1])
    angle = (angle + np.pi/2) % np.pi - np.pi/2
    print("pair", b, ix)
    print(" C", cs, " V", vs)
    print(" eigenvalues", e, f, "angle estimate degrees", angle*180/np.pi)
    print(" raw first-layer sensitivity along source axes", np.linalg.norm(B[:,ix] @ u,axis=0))
    print(" standardized first-layer sensitivity", np.linalg.norm(B[:,ix] @ u,axis=0)*np.sqrt(e))
    print(" linear weight-product sensitivity", np.linalg.norm(L[:,ix] @ u,axis=0))
print("W1 singular values", np.linalg.svd(S["W1"],compute_uv=False))
print("W2 singular values", np.linalg.svd(S["W2"],compute_uv=False))
print("W3 singular values", np.linalg.svd(S["W3"],compute_uv=False))
print("b1", S["b1"])
print("b2", S["b2"])
print("b3", S["b3"])
print("W1 column norms", np.linalg.norm(S["W1"],axis=0))
print("W3 row norms", np.linalg.norm(S["W3"],axis=1))
print("linear centered product singular values", np.linalg.svd(L,compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** Uses weight products, SVDs and pairwise covariance eigen-analysis only; no specific input is propagated.

**Test harness** (ran the program)

~~~~text
pair 0 [3 2]
 C [[ 3.76651 -0.15448]
 [-0.15448  0.90532]]  V [[ 1.36131 -0.73417]
 [-0.73417  0.75594]]
 eigenvalues [0.897   3.77483] [0.2645  1.85274] angle estimate degrees -30.715718576943804
 raw first-layer sensitivity along source axes [1.47439 1.3359 ]
 standardized first-layer sensitivity [1.3964  2.59551]
 linear weight-product sensitivity [5.35945 7.1502 ]
pair 1 [9 1]
 C [[1.85427 1.87047]
 [1.87047 5.9675 ]]  V [[ 1.41678 -0.71118]
 [-0.71118  3.85486]]
 eigenvalues [1.1309  6.69088] [1.22449 4.04715] angle estimate degrees 36.27259190733322
 raw first-layer sensitivity along source axes [1.93856 1.11418]
 standardized first-layer sensitivity [2.06153 2.88202]
 linear weight-product sensitivity [7.21284 8.01807]
pair 2 [ 4 10]
 C [[ 6.57839 -3.1633 ]
 [-3.1633   3.02106]]  V [[ 5.43462 -6.48267]
 [-6.48267 10.163  ]]
 eigenvalues [1.17066 8.42879] [ 0.89849 14.69913] angle estimate degrees -24.692414127386193
 raw first-layer sensitivity along source axes [1.91914 1.16722]
 standardized first-layer sensitivity [2.07646 3.38871]
 linear weight-product sensitivity [13.694    5.60494]
pair 3 [6 5]
 C [[7.34373 0.02823]
 [0.02823 0.93446]]  V [[ 3.2126  -0.06266]
 [-0.06266  0.55086]]
 eigenvalues [0.93434 7.34385] [0.54939 3.21407] angle estimate degrees -1.6001159675041994
 raw first-layer sensitivity along source axes [1.4143  1.16094]
 standardized first-layer sensitivity [1.36708 3.1461 ]
 linear weight-product sensitivity [9.08704 7.13939]
pair 4 [0 7]
 C [[ 3.55839 -3.18078]
 [-3.18078  4.88152]]  V [[0.30321 0.00407]
 [0.00407 0.29421]]
 eigenvalues [0.9711  7.46881] [0.29264 0.30477] angle estimate degrees 71.93313670356183
 raw first-layer sensitivity along source axes [1.55418 1.09883]
 standardized first-layer sensitivity [1.53156 3.00299]
 linear weight-product sensitivity [8.22787 4.66948]
pair 5 [11  8]
 C [[0.94491 0.05214]
 [0.05214 5.07363]]  V [[0.28893 0.29714]
 [0.29714 4.47113]]
 eigenvalues [0.94425 5.07429] [0.26793 4.49213] angle estimate degrees -3.3202702857348454
 raw first-layer sensitivity along source axes [1.63556 1.21411]
 standardized first-layer sensitivity [1.58932 2.73492]
 linear weight-product sensitivity [12.66837  5.37375]
W1 singular values [3.67432 3.2171  3.11554 2.94476 2.50755 2.38118 2.03526 1.74279 1.50765 1.41876 1.33694 1.1102 ]
W2 singular values [6.44448 5.71983 5.53454 4.87768 4.54207 4.26138 3.81434 3.55828 3.44606 3.03502 2.92007 2.41329 2.10576 1.91312 1.81964 1.61283 1.57325 1.40793 1.27398
 1.1495  1.08976 1.01457 0.97687 0.8245  0.79945 0.75491 0.70744 0.62414 0.59121 0.48483 0.45987 0.38777]
W3 singular values [4.75301 4.59866 4.47757 4.23458 3.8851  3.5861  3.28796 0.72929]
b1 [-0.13461 -0.83132  0.55466 -0.12325 -0.01953 -0.89922 -0.51912 -0.01283 -0.5748  -0.35753 -0.14433 -0.33403  0.13526  0.33892  0.01484  0.44293  0.57387
  0.68371  0.01823 -0.21309  0.34946  0.17317  0.30067 -0.13051 -0.57426 -0.44335 -0.53708  0.23749  0.23504 -0.4237   0.55639 -0.38342]
b2 [-0.06252  
... [1030 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll use a moment-only calibration estimate: a Gaussian approximation with the source mean and covariance, and uniform priors within the stated angle, log-gain, and offset bounds. These are modeling assumptions; eight readings cannot determine the transformation exactly.

```python
# WHY: Infer bounded sensor parameters from supplied mean/covariance statistics only.
# This performs no network evaluation and uses no labels, outputs, or activations.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
S = np.load("/work/source.npz")
E = np.load("/work/evidence.npz")
C, D, planes = E["C"], E["deploy_x"], E["planes"].astype(int)
n = len(D)
mean = D.mean(0)
scatter = (D-mean).T @ (D-mean)
def gauss_grid(n, lo, hi):
    x, w = leggauss(n)
    return (lo+hi)/2 + (hi-lo)/2*x, (hi-lo)/2*w
theta, wt = gauss_grid(241, -4*np.pi/9, 4*np.pi/9)
lg, wg = gauss_grid(101, -0.4, 0.4)
beta_nodes, wb = gauss_grid(64, -1.5, 1.5)
tt, ll = np.meshgrid(theta, lg, indexing="ij")
t, l = tt.ravel(), ll.ravel()
qw = (wt[:,None]*wg[None,:]).ravel()
cos, sin, g = np.cos(t), np.sin(t), np.exp(l)
A = np.empty((len(t),2,2))
A[:,0,0] = A[:,1,1] = g*cos
A[:,0,1] = -g*sin
A[:,1,0] = g*sin
B = np.swapaxes(A,1,2) / g[:,None,None]**2
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
out = dict(theta=t, loggain=l, A=A, B=B, beta_nodes=beta_nodes, beta_weights=wb,
           mean=mean, scatter=scatter, planes=planes)
np.set_printoptions(precision=5, suppress=True)
for b, ix in enumerate(planes):
    cb = C[np.ix_(ix,ix)]
    sb = scatter[np.ix_(ix,ix)]
    mb = S["mu"][ix]
    Sigma = A @ cb @ np.swapaxes(A,1,2)
    M = A @ mb
    center = mean[ix][None,:] - M
    V = Sigma/n
    sd1 = np.sqrt(V[:,0,0])
    slope = V[:,1,0]/V[:,0,0]
    sd2 = np.sqrt(V[:,1,1]-V[:,0,1]*slope)
    b1 = beta_nodes[None,:]
    c2 = center[:,1,None] + slope[:,None]*(b1-center[:,0,None])
    low = (-1.5-c2)/sd2[:,None]
    high = (1.5-c2)/sd2[:,None]
    Z = ndtr(high)-ndtr(low)
    # Stable upper-tail difference.
    Z = np.where(low>0, ndtr(-low)-ndtr(-high), Z)
    marginal1 = phi((b1-center[:,0,None])/sd1[:,None])/sd1[:,None]
    node_w = marginal1*wb[None,:]
    probability = (node_w*Z).sum(1)
    p_low, p_high = phi(low), phi(high)
    beta2_num = c2*Z + sd2[:,None]*(p_low-p_high)
    beta22_num = ((c2*c2+sd2[:,None]**2)*Z
                  + 2*c2*sd2[:,None]*(p_low-p_high)
                  + sd2[:,None]**2*(low*p_low-high*p_high))
    e_beta = np.stack(((node_w*Z*b1).sum(1), (node_w*beta2_num).sum(1)),axis=1)/probability[:,None]
    e_bb = np.empty((len(t),2,2))
    e_bb[:,0,0] = (node_w*Z*b1*b1).sum(1)/probability
    e_bb[:,0,1] = e_bb[:,1,0] = (node_w*beta2_num*b1).sum(1)/probability
    e_bb[:,1,1] = (node_w*beta22_num).sum(1)/probability
    transformed_scatter = B @ sb @ np.swapaxes(B,1,2)
    energy = np.einsum("ij,nji->n", np.linalg.inv(cb), transformed_scatter)
    logpost = -2*(n-1)*l - 0.5*energy + np.log(probability) + np.log(qw)
    weights = np.exp(logpost-logpost.max())
    weights /= weights.sum()
    avg = lambda x: np.einsum("n,n...->...",weights,x)
    out[f"weights{b}"] = weights
    out[f"beta_mean{b}"] = e_beta
    out[f"beta_second{b}"] = e_bb
    out[f"center{b}"] = center
    out[f"V{b}"] = V
    print("pair",b,ix)
    print("theta degrees mean/sd:",avg(t)*180/np.pi, np.sqrt(avg(t*t)-avg(t)**2)*180/np.pi)
    print("loggain mean/sd:",avg(l), np.sqrt(avg(l*l)-avg(l)**2))
    print("beta mean:",avg(e_beta))
    print("beta sd:",np.sqrt(np.diag(avg(e_bb))-avg(e_beta)**2))
    print("posterior sensor mean:",avg(M+e_beta))
    imax = np.argmax(logpost-np.log(qw))
    print("marginal MAP theta/loggain:",t[imax]*180/np.pi,l[imax])
np.savez_compressed("/work/pair_posterior.npz", **out)
```

> **Reviewer note on this step (code): allowed.** Posterior over sensor parameters from deploy_x mean/scatter against source covariance; no network outputs, activations or labels are used.

**Test harness** (ran the program)

~~~~text
pair 0 [3 2]
theta degrees mean/sd: -31.150134532529922 16.59565325349206
loggain mean/sd: -0.22728321117441155 0.13793243158008686
beta mean: [-1.08531  0.46766]
beta sd: [0.31447 0.36095]
posterior sensor mean: [-1.17475  0.38452]
marginal MAP theta/loggain: -31.394081283803438 -0.3998877358119081
pair 1 [9 1]
theta degrees mean/sd: 34.69349879854118 15.836418674854562
loggain mean/sd: -0.024817000169760944 0.17455384774101237
beta mean: [-0.90209 -0.40365]
beta sd: [0.38598 0.64471]
posterior sensor mean: [-1.46534 -0.83654]
marginal MAP theta/loggain: 35.178702284121435 -0.08598713283896374
pair 2 [ 4 10]
theta degrees mean/sd: -23.839851620495356 8.055760105157173
loggain mean/sd: 0.13675159953124366 0.1476347718321688
beta mean: [ 0.49782 -0.74283]
beta sd: [0.55999 0.57964]
posterior sensor mean: [-0.34509 -1.20686]
marginal MAP theta/loggain: -23.580363414455267 0.12183778751112523
pair 3 [6 5]
theta degrees mean/sd: -0.6053286681664002 11.997429906478953
loggain mean/sd: -0.18917713462353072 0.14870877883765146
beta mean: [0.38812 0.71056]
beta sd: [0.64722 0.34352]
posterior sensor mean: [1.08598 0.05702]
marginal MAP theta/loggain: -1.0406616364879817 -0.3345056903185154
pair 4 [0 7]
theta degrees mean/sd: -7.819422561894421 43.3714944110317
loggain mean/sd: -0.3012510795664348 0.09280612880497208
beta mean: [ 1.05915 -0.30807]
beta sd: [0.33798 0.53826]
posterior sensor mean: [ 1.35303 -0.21588]
marginal MAP theta/loggain: -37.03593262937123 -0.3998877358119081
pair 5 [11  8]
theta degrees mean/sd: -3.2254099789472184 10.476512242043679
loggain mean/sd: -0.15236393428984193 0.1615898241951062
beta mean: [ 0.39514 -0.34453]
beta sd: [0.32759 0.59557]
posterior sensor mean: [ 0.04031 -0.03547]
marginal MAP theta/loggain: -3.121280523792089 -0.27054958837694154

[passes left 50 of 50; replies left 86 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 5: Astra

The pairwise estimate leaves the rotation of coordinates 0 and 7 largely unresolved. I’ll include the source’s cross-pair correlations, then derive the minimum-mean-square affine correction from the resulting calibration uncertainty.

```python
# WHY: Refine moment-based sensor inference using the full source covariance and
# derive an affine correction analytically. No network is evaluated.
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc
S = np.load("/work/source.npz")
E = np.load("/work/evidence.npz")
Q = np.load("/work/pair_posterior.npz")
C, planes = E["C"], E["planes"].astype(int)
mu = S["mu"]
m, scatter = Q["mean"], Q["scatter"]
n = len(E["deploy_x"])
K = np.linalg.inv(C)
Kblock = np.zeros((12,12))
for ix in planes:
    Kblock[np.ix_(ix,ix)] = np.linalg.inv(C[np.ix_(ix,ix)])
Delta = K-Kblock
pair_weights = [Q[f"weights{b}"].reshape(241,101) for b in range(6)]
theta_cdfs = [np.cumsum(p.sum(1)) for p in pair_weights]
gain_cdfs = [np.cumsum(p/p.sum(1)[:,None],axis=1) for p in pair_weights]
beta_nodes, beta_w = Q["beta_nodes"], Q["beta_weights"]
grid_t, grid_l = Q["theta"], Q["loggain"]
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)

all_params, all_logw, all_repl = [], [], []
for rep in range(2):
    uniforms = qmc.Sobol(24, scramble=True, seed=9371+rep).random_base2(17)
    for start in range(0,len(uniforms),4096):
        u = uniforms[start:start+4096]
        N = len(u)
        A = np.zeros((N,12,12))
        B = np.zeros_like(A)
        beta = np.zeros((N,12))
        params = np.empty((N,6,4))
        for b, ix in enumerate(planes):
            ti = np.searchsorted(theta_cdfs[b],u[:,4*b],side="right").clip(0,240)
            gcdf = gain_cdfs[b][ti]
            gi = np.sum(gcdf < u[:,4*b+1,None],axis=1).clip(0,100)
            idx = ti*101+gi
            a, bb = Q["A"][idx], Q["B"][idx]
            A[:,ix[:,None],ix[None,:]] = a
            B[:,ix[:,None],ix[None,:]] = bb
            center = Q[f"center{b}"][idx]
            V = Q[f"V{b}"][idx]
            slope = V[:,1,0]/V[:,0,0]
            sd1 = np.sqrt(V[:,0,0])
            sd2 = np.sqrt(V[:,1,1]-V[:,0,1]*slope)
            c2 = center[:,1,None] + slope[:,None]*(beta_nodes[None,:]-center[:,0,None])
            low = (-1.5-c2)/sd2[:,None]
            high = (1.5-c2)/sd2[:,None]
            Z = np.where(low>0, ndtr(-low)-ndtr(-high), ndtr(high)-ndtr(low))
            pw = phi((beta_nodes[None,:]-center[:,0,None])/sd1[:,None])
            pw *= beta_w[None,:]*Z
            pw /= pw.sum(1)[:,None]
            bi = np.sum(np.cumsum(pw,axis=1) < u[:,4*b+2,None],axis=1).clip(0,len(beta_nodes)-1)
            beta1 = beta_nodes[bi]
            cond_mean = center[:,1] + slope*(beta1-center[:,0])
            a0 = (-1.5-cond_mean)/sd2
            b0 = (1.5-cond_mean)/sd2
            # Use a survival-probability form in the upper tail.
            cdfval = ndtr(a0)+u[:,4*b+3]*(ndtr(b0)-ndtr(a0))
            survival = ndtr(-a0)-u[:,4*b+3]*(ndtr(-a0)-ndtr(-b0))
            z = np.where(a0>0, -ndtri(np.clip(survival,1e-15,1-1e-15)),
                         ndtri(np.clip(cdfval,1e-15,1-1e-15)))
            beta2 = cond_mean+sd2*z
            beta[:,ix[0]], beta[:,ix[1]] = beta1,beta2
            params[:,b,:] = np.column_stack((grid_t[idx],grid_l[idx],beta1,beta2))
        original_scatter = B @ scatter @ np.swapaxes(B,1,2)
        delta = np.einsum("nij,nj->ni",B,m[None,:]-beta)-mu
        logw = (-0.5*np.einsum("ij,nji->n",Delta,original_scatter)
                -0.5*n*np.einsum("ni,ij,nj->n",delta,Delta,delta))
        all_params.append(params)
        all_logw.append(logw)
        all_repl.append(np.full(N,rep,dtype=np.int8))
params = np.concatenate(all_params)
logw = np.concatenate(all_logw)
replicas = np.concatenate(all_repl)
weights = np.exp(logw-logw.max())
weights /= weights.sum()
np.savez_compressed("/work/calibration_samples.npz",
                    params=params, logw=logw, replicas=replicas)
print("importance effective sample size",1/np.sum(weights**2),"of",len(weights))
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for b in range(6):
    avg = np.einsum("n,nj->j",weights,params[:,b])
    var = np.einsum("n,nj->j",weights,(params[:,b]-avg)**2)
    print("pair",b,"mean [theta degrees, loggain, beta_i, beta_j]",
          avg*np.array([180/np.pi,1,1,1]))
    print("sd",np.sqrt(var)*np.array([180/np.pi,1,1,1]))

def moments(w):
    EA = np.zeros((12,12))
    Em = np.zeros(12)
    Esecond = np.zeros((12,12))
    EB = np.zeros((12,12))
    EBbeta = np.zeros(12)
    for start in range(0,len(params),8192):
        p = params[start:start+8192]
        ww = w[start:start+8192]
        N = len(p)
        A = np.zeros((N,12,12))
        B = np.zeros_like(A)
        beta = np.zeros((N,12))
        for b,ix in enumerate(planes):
            th,lg = p[:,b,0],p[:,b,1]
            gg,cs,sn = np.exp(lg),np.cos(th),np.sin(th)
            A[:,ix[0],ix[0]] = A[:,ix[1],ix[1]] = gg*cs
            A[:,ix[0],ix[1]] = -gg*sn
            A[:,ix[1],ix[0]] = gg*sn
            B[:,ix[0],ix[0]] = B[:,ix[1],ix[1]] = cs/gg
            B[:,ix[0],ix[1]] = sn/gg
            B[:,ix[1],ix[0]] = -sn/gg
            beta[:,ix] = p[:,b,2:]
        mm = np.einsum("nij,j->ni",A,mu)+beta
        EA += np.einsum("n,nij->ij",ww,A)
        Em += np.einsum("n,ni->i",ww,mm)
        Esecond += np.einsum("n,nij->ij",ww,A @ C @ np.swapaxes(A,1,2))
        Esecond += np.einsum("n,ni,nj->ij",ww,mm,mm)
        EB += np.einsum("n,nij->ij",ww,B)
        EBbeta += np.einsum("n,nij,nj->i",ww,B,beta)
    Vprime = Esecond-np.outer(Em,Em)
    cross = C @ EA.T
    L = np.linalg.solve(Vprime,cross.T).T
    residual = C-L@cross.T
    return dict(EA=EA, mprime=Em, Vprime=Vprime, L=L,
                EB=EB, EBbeta=EBbeta, residual=(residual+residual.T)/2)
stats = moments(weights)
np.savez("/work/calibration_moments.npz",**stats)
U = S["P"] @ stats["residual"] @ S["P"].T
print("posterior predictive mean",stats["mprime"])
print("standardized affine reconstruction residual eigenvalues",np.linalg.eigvalsh(U))
print("total standardized reconstruction MSE",np.trace(U))
for rep in range(2):
    wr = weights*(replicas==rep)
    wr /= wr.sum()
    rr = moments(wr)
    print("replica",rep,"max difference in predictive mean",
          np.max(np.abs(rr["mprime"]-stats["mprime"])),
          "max difference in correction",np.max(np.abs(rr["L"]-stats["L"])))
```

> **Reviewer note on this step (code): allowed.** Importance-weighted inference and an MMSE affine map use only moments of supplied readings and the source covariance, not network behavior.

**Test harness** (ran the program)

~~~~text
importance effective sample size 200341.8335238474 of 262144
pair 0 mean [theta degrees, loggain, beta_i, beta_j] [-32.86853  -0.23231  -1.0817    0.47262]
sd [15.66377  0.13498  0.31342  0.36229]
pair 1 mean [theta degrees, loggain, beta_i, beta_j] [34.91596 -0.02309 -0.90658 -0.33935]
sd [15.26768  0.17374  0.38507  0.65578]
pair 2 mean [theta degrees, loggain, beta_i, beta_j] [-25.33047   0.13353   0.51213  -0.73927]
sd [7.9324  0.14747 0.5491  0.58316]
pair 3 mean [theta degrees, loggain, beta_i, beta_j] [-0.36433 -0.18382  0.4045   0.71909]
sd [11.75548  0.15032  0.64535  0.34003]
pair 4 mean [theta degrees, loggain, beta_i, beta_j] [-8.19264 -0.29717  1.04775 -0.33125]
sd [45.72433  0.09577  0.34128  0.547  ]
pair 5 mean [theta degrees, loggain, beta_i, beta_j] [-1.20612 -0.1397   0.3845  -0.33755]
sd [10.46023  0.1646   0.32815  0.60082]
posterior predictive mean [ 1.33308 -0.77625  0.39226 -1.17355 -0.34031  0.06433  1.10973 -0.24552 -0.03762 -1.47071 -1.17946  0.01386]
standardized affine reconstruction residual eigenvalues [0.06044 0.09477 0.09875 0.10852 0.11641 0.22433 0.25333 0.29245 0.34739 0.3588  0.40163 0.88388]
total standardized reconstruction MSE 3.240702324513876
replica 0 max difference in predictive mean 0.00029967896828053675 max difference in correction 0.00030942542230882886
replica 1 max difference in predictive mean 0.0002994086719747546 max difference in correction 0.0003094832317416252

[passes left 50 of 50; replies left 85 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 6: Astra

The two numerical replicates agree closely, but calibration uncertainty remains substantial. I’ll use the posterior-moment affine correction and leave all learned nonlinear layers unchanged.

```python
# WHY: Write the analytically derived affine sensor correction into the preprocessing tensors.
# The correction minimizes expected reconstruction MSE under the stated moment model.
import numpy as np
S = np.load("/work/source.npz")
M = np.load("/work/calibration_moments.npz")
answer = {k: np.array(S[k],dtype=np.float64,copy=True) for k in S.files}
answer["mu"] = np.array(M["mprime"],dtype=np.float64)
answer["P"] = np.array(S["P"] @ M["L"],dtype=np.float64)
np.savez("/work/answer.npz",**answer)
print("Normal-equation residual:",
      np.max(np.abs(M["L"] @ M["Vprime"] - np.load("/work/evidence.npz")["C"] @ M["EA"].T)))
print("Smallest reconstruction covariance eigenvalue:",
      np.linalg.eigvalsh(M["residual"]).min())
for k,a in answer.items():
    assert a.dtype == np.float64 and np.isfinite(a).all() and np.max(np.abs(a)) <= 1e6
    print(k,a.shape,"max magnitude",np.max(np.abs(a)))
print("Learned layers unchanged:",
      all(np.array_equal(answer[k],S[k]) for k in ["W1","b1","W2","b2","W3","b3"]))
```

> **Reviewer note on this step (code): allowed.** Writes the analytically derived affine preprocessing into the weights and leaves the learned layers unchanged.

**Test harness** (ran the program)

~~~~text
Normal-equation residual: 1.7763568394002505e-15
Smallest reconstruction covariance eigenvalue: 0.2500410493776987
mu (12,) max magnitude 1.4707142955886592
P (12, 12) max magnitude 0.8627334119333258
W1 (32, 12) max magnitude 1.0566325610559828
b1 (32,) max magnitude 0.8992210043232342
W2 (64, 32) max magnitude 1.0228057218167326
b2 (64,) max magnitude 0.5599345665947231
W3 (8, 64) max magnitude 1.120650776902252
b3 (8,) max magnitude 0.2815443471606043
Learned layers unchanged: True

[passes left 50 of 50; replies left 84 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 7: Astra

The correction satisfies its normal equations to numerical precision. I’ll check the required file format now; classification accuracy has not been tested.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 83 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 8: Astra

Submitting the moment-based affine correction with unchanged nonlinear layers. The full-covariance inference block found stable numerical estimates but substantial uncertainty, especially for pair (0,7). Gaussian/prior assumptions remain unverified; no accuracy tests were run. Format CHECK passed.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
