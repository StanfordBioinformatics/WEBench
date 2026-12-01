# Conversation: Replace a classifier's ReLU units with absolute-value units (84 units), case 10

| | |
|---|---|
| Task | [Replace a classifier's ReLU units with absolute-value units](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 68 |
| Test runs used | 50 of 50 |
| Thinking time | 42 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver used weight-only analysis to find the redundant units: 14 duplicate pairs, 14 antipodal pairs, 4 cancelling same-sign pairs, 12 always-on units absorbed as linear, and 3 quiet units treated as linear. This left 81 absolute-value groups. It merged these greedily down to 74 and then refined their directions with L-BFGS on a Frobenius objective between sums of even-order tensor powers of the unit directions. These directions were taken in a metric from the calibration second moment, and the output weights were solved in closed form. The combined linear map was reduced by a covariance-weighted SVD to rank 10 and written as 10 abs units biased to stay positive over the box; this file was chosen among 8 prebuilt candidates by comparing their outputs from EXECUTE.

**Rule check (followed the rules):** Candidates were built by weight-tensor compression using only calibration mean and covariance, and the final one was picked among prebuilt files by EXECUTE comparisons. No forward pass ran outside EXECUTE and no weights were fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights for split units and certify any fixed-sign units over the box, without running the network.

```python
# WHY: Inspect weight structure and compute interval certificates over the full input box.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()))
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"]); A=np.asarray(W["src_A"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
lower=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
upper=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
active=np.flatnonzero(lower>=0); inactive=np.flatnonzero(upper<=0)
print("box active:", active, "box inactive:", inactive)
T=np.column_stack((S,b))
norm=np.linalg.norm(T,axis=1)
U=T/norm[:,None]
sim=U@U.T
np.fill_diagonal(sim, -np.inf)
near=sim.max(axis=1)
print("nearest cosine quantiles", np.quantile(near,[0,.1,.25,.5,.75,.9,1]))
pairs=[(float(sim[i,j]),i,j) for i in range(128) for j in range(i) if sim[i,j]>.95]
print("pairs > .95", sorted(pairs, reverse=True))
print("output column norm quantiles",np.quantile(np.linalg.norm(A,axis=0),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/inspection.npz", lower=lower, upper=upper, norm=norm, similarity=sim)
```

> **Reviewer note on this step (code): allowed.** Full-box interval bounds and weight-row cosines; no network is run.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
keys: ['src_W', 'src_b', 'src_A', 'src_c', 'box_lo', 'box_hi', 'calibration']
src_W (128, 128) float64 range -0.9726333618164062 1.032832384109497
src_b (128,) float64 range -1.9256566762924194 14.93758487701416
src_A (12, 128) float64 range -0.823968768119812 0.842492401599884
src_c (12,) float64 range -3.4611916542053223 1.0958898067474365
box_lo (128,) float64 range 0.0 0.0
box_hi (128,) float64 range 2.25 12.25
calibration (512, 128) float64 range 0.0 8.29269027709961
box active: [] box inactive: []
nearest cosine quantiles [0.17172049 0.30837334 0.36256332 0.39761374 0.97912236 0.99999724
 0.99999858]
pairs > .95 [(0.9999985840205831, 52, 21), (0.999998517582461, 76, 66), (0.9999983381484097, 61, 24), (0.9999982184708772, 8, 6), (0.9999981540829896, 37, 10), (0.9999977506777522, 122, 77), (0.9999972351838476, 90, 28), (0.9999963438565671, 88, 50), (0.9999943922539586, 92, 55), (0.9999936608798736, 86, 58), (0.9999930543415227, 114, 4), (0.9999898432508741, 94, 73), (0.99998580565516, 33, 0), (0.9999793689821838, 123, 9), (0.9903166814221329, 71, 22), (0.9844070391662859, 93, 22), (0.9837942585910934, 120, 22), (0.9817618179040505, 93, 71), (0.9811631974866626, 120, 71), (0.977565057514717, 22, 14), (0.9771737600349917, 42, 22), (0.976581251134182, 22, 3), (0.9753018513067281, 120, 93), (0.9749189648330203, 71, 14), (0.97453122384697, 71, 42), (0.973942851964568, 71, 3), (0.9690541522460638, 93, 14), (0.9687181144480743, 93, 42), (0.9685326897546983, 120, 14), (0.968129169090505, 93, 3), (0.9681263390953139, 120, 42), (0.9675152948493583, 120, 3), (0.9639535910074609, 112, 22), (0.9619751729160835, 42, 14), (0.9613559899530217, 14, 3), (0.9613462142909112, 112, 71), (0.9609825355090551, 42, 3), (0.9556029713945499, 112, 93), (0.9550300591550798, 120, 112)]
output column norm quantiles [0.01300752 0.06511593 0.11130002 0.19735914 0.34519991 0.66127857
 1.47441609]

[passes left 50 of 50; replies left 89 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 2: Astra

There are 14 nearly identical row pairs, consistent with split units. I’ll also check for cancelling pairs and use only calibration mean/covariance to characterize likely affine or negligible units.

```python
# WHY: Analyze row relationships and weight projections of permitted data summary statistics, not individual activations.
import numpy as np
S=W["src_W"]; b=W["src_b"]; A=W["src_A"]; X=W["calibration"]
mu=X.mean(axis=0)
Y=X-mu
cov=Y.T@Y/(len(X)-1)
np.savez("/work/moments.npz",mu=mu,cov=cov)
T=np.column_stack((S,b)); norm=np.linalg.norm(T,axis=1); U=T/norm[:,None]
sim=U@U.T
outnorm=np.linalg.norm(A,axis=0)
m=S@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",S,cov,S),0))
B=A*norm[None,:]
print("negative row pairs < -.90:")
print(sorted((float(sim[i,j]),i,j) for i in range(128) for j in range(i) if sim[i,j]<-.90))
print("index  |W,b|  |A|   invariant-strength  bias  mean/sd  mean   sd   nearest(index,cos)")
for i in range(128):
    others=np.abs(sim[i]).copy(); others[i]=0; j=others.argmax()
    print(f"{i:3d} {norm[i]:7.3f} {outnorm[i]:7.4f} {norm[i]*outnorm[i]:8.4f} {b[i]:8.3f} {m[i]/sd[i]:8.3f} {m[i]:8.3f} {sd[i]:8.3f} ({j:3d},{sim[i,j]: .7f})")
print("output rank singular values:",np.linalg.svd(A,compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** Uses only the calibration mean and covariance, not per-input activations.

**Test harness** (ran the program)

~~~~text
negative row pairs < -.90:
[(-0.9999967144170435, 99, 64), (-0.9999944469593233, 32, 12), (-0.9999923245964987, 115, 72), (-0.9999918579693297, 70, 41), (-0.999991325087805, 81, 69), (-0.9999912688521022, 56, 34), (-0.9999895318792258, 79, 20), (-0.9999856138898859, 103, 1), (-0.9999806029592841, 96, 18), (-0.9999791348443668, 57, 30), (-0.9999787115324269, 78, 48), (-0.9999784583727458, 51, 39), (-0.9999767294221547, 116, 63), (-0.9999634034833746, 110, 44)]
index  |W,b|  |A|   invariant-strength  bias  mean/sd  mean   sd   nearest(index,cos)
  0   1.737  0.2637   0.4582   -0.566    0.331    0.813    2.460 ( 33, 0.9999858)
  1   1.400  0.0659   0.0922    0.109    0.844    2.702    3.202 (103,-0.9999856)
  2   0.685  0.2464   0.1689   -0.062   -0.063   -0.065    1.034 ( 36,-0.3984880)
  3   5.454  0.0859   0.4683    5.345    3.406    4.943    1.451 ( 22, 0.9765813)
  4   1.474  0.0713   0.1051    0.149   -0.033   -0.097    2.961 (114, 0.9999931)
  5   1.626  0.1683   0.2736    0.023    0.060    0.246    4.089 ( 24, 0.4354671)
  6   1.546  0.0744   0.1151   -0.102    0.113    0.416    3.672 (  8, 0.9999982)
  7   0.732  0.2462   0.1802   -0.006   -0.802   -0.837    1.044 (124, 0.4106717)
  8   1.662  0.1158   0.1924   -0.109    0.117    0.462    3.948 (  6, 0.9999982)
  9   0.584  1.4404   0.8415    0.456    0.302    0.221    0.732 (123, 0.9999794)
 10   0.671  0.2042   0.1371    0.025    0.650    0.715    1.100 ( 37, 0.9999982)
 11   0.387  0.5622   0.2177    0.027    0.265    0.239    0.903 (106,-0.3930330)
 12   1.215  0.0440   0.0534   -0.029   -0.617   -1.139    1.845 ( 32,-0.9999944)
 13   0.694  0.3044   0.2114    0.040    0.286    0.420    1.465 ( 80, 0.3668471)
 14   4.612  0.0894   0.4124    4.525    3.031    3.275    1.080 ( 22, 0.9775651)
 15   0.371  0.6007   0.2230   -0.015    0.541    0.389    0.719 ( 83,-0.3499822)
 16   1.210  0.0841   0.1017    0.126   -2.436   -2.644    1.086 ( 70,-0.2410994)
 17   0.367  0.4821   0.1768   -0.030   -0.538   -0.368    0.684 ( 54,-0.3845731)
 18   0.719  0.1301   0.0936    0.106    0.396    0.667    1.685 ( 96,-0.9999806)
 19   0.768  0.3121   0.2397   -0.010    0.393    0.719    1.827 ( 56, 0.3823924)
 20   2.120  0.0495   0.1049   -0.106   -0.038   -0.125    3.288 ( 79,-0.9999895)
 21   1.551  0.0892   0.1384    0.061   -0.095   -0.334    3.513 ( 52, 0.9999986)
 22   6.373  0.6687   4.2619    6.351    3.223    6.020    1.868 ( 71, 0.9903167)
 23   0.357  0.5309   0.1897   -0.060    0.112    0.080    0.716 ( 17, 0.3667350)
 24   0.768  0.1169   0.0898    0.034   -0.265   -0.444    1.678 ( 61, 0.9999983)
 25   0.391  0.7012   0.2745    0.078    0.985    0.518    0.526 ( 29, 0.4501110)
 26   1.518  0.1499   0.2274   -0.055    0.500    1.351    2.700 ( 88,-0.3567734)
 27   1.394  0.1189   0.1658    0.149   -0.093   -0.269    2.896 (117, 0.3940587)
 28   4.123  0.1403   0.5785   -1.541    0.322    1.820    5.658 ( 90, 0.9999972)
 29   0.435  0.6091   0.2647    0.017    0.190    0.167    0.883 ( 28, 0
... [8286 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The head also has 14 nearly antipodal pairs. I’ll inspect their output weights to distinguish nonlinear terms from terms that can be absorbed into an affine map.

```python
# WHY: Examine exact weight-level cancellation, output alignment, and affine rank in paired units.
import numpy as np
S=W["src_W"]; b=W["src_b"]; A=W["src_A"]
T=np.column_stack((S,b)); n=np.linalg.norm(T,axis=1); U=T/n[:,None]
B=A*n[None,:]; sim=U@U.T
pairs=[]
for i in range(128):
    for j in range(i+1,128):
        if abs(sim[i,j])>.999:
            pairs.append((i,j,1 if sim[i,j]>0 else -1))
print("i j orientation   output-cos  |B_i+B_j|  |B_i-B_j|  ||difference rows||")
for i,j,s in pairs:
    cos=B[:,i]@B[:,j]/(np.linalg.norm(B[:,i])*np.linalg.norm(B[:,j]))
    print(f"{i:3d} {j:3d} {s:2d} {cos: .8f} {np.linalg.norm(B[:,i]+B[:,j]):10.6f} {np.linalg.norm(B[:,i]-B[:,j]):10.6f} {np.linalg.norm(U[i]-s*U[j]):10.6f}")
print("paired sum norms sorted:")
print(sorted((float(np.linalg.norm(B[:,i]+B[:,j])),i,j,s) for i,j,s in pairs))
np.savez("/work/pairs.npz",pairs=np.array(pairs,dtype=np.int64))
```

> **Reviewer note on this step (code): allowed.** Analyses pair structure from weights only.

**Test harness** (ran the program)

~~~~text
i j orientation   output-cos  |B_i+B_j|  |B_i-B_j|  ||difference rows||
  0  33  1 -0.99999320   0.001695   0.916322   0.005328
  1 103 -1  0.99997767   0.221123   0.036773   0.005364
  4 114  1  0.99999522   0.272072   0.061883   0.003727
  6   8  1  0.99999293   0.307427   0.077315   0.001888
  9 123  1 -0.99999708   0.003284   1.680364   0.006424
 10  37  1  0.99999784   0.259161   0.014992   0.001921
 12  32 -1  0.99976707   0.168832   0.062062   0.003333
 18  96 -1  0.99996110   0.196411   0.009323   0.006228
 20  79 -1  0.99990242   0.180936   0.028855   0.004576
 21  52  1  0.99999688   0.241775   0.034996   0.001683
 24  61  1  0.99998823   0.262521   0.082884   0.001823
 28  90  1 -0.99997958   0.005152   1.153461   0.002352
 30  57 -1  0.99993523   0.157993   0.062964   0.006460
 34  56 -1  0.99996064   0.271289   0.067068   0.004179
 39  51 -1  0.99997795   0.252670   0.043258   0.006564
 41  70 -1  0.99987429   0.191142   0.002033   0.004035
 44 110 -1  0.99997598   0.224123   0.067410   0.008555
 48  78 -1  0.99997218   0.192879   0.031711   0.006525
 50  88  1  0.99999419   0.274831   0.036677   0.002704
 55  92  1  0.99998154   0.158080   0.013558   0.003349
 58  86  1  0.99999770   0.255918   0.076273   0.003561
 63 116 -1  0.99996404   0.195313   0.062077   0.006822
 64  99 -1  0.99991401   0.232652   0.089471   0.002563
 66  76  1  0.99999489   0.225473   0.063811   0.001722
 69  81 -1  0.99996528   0.233410   0.057675   0.004165
 72 115 -1  0.99989513   0.270450   0.048921   0.003918
 73  94  1 -0.99999029   0.001748   0.727570   0.004507
 77 122  1  0.99996458   0.222500   0.040655   0.002121
paired sum norms sorted:
[(0.0016952428056773896, 0, 33, 1), (0.0017477112536185447, 73, 94, 1), (0.003284223195254364, 9, 123, 1), (0.005152102389544247, 28, 90, 1), (0.15799301840179575, 30, 57, -1), (0.15807964047607537, 55, 92, 1), (0.16883249908814688, 12, 32, -1), (0.18093572328700694, 20, 79, -1), (0.19114209117728778, 41, 70, -1), (0.19287886114733332, 48, 78, -1), (0.19531297669365946, 63, 116, -1), (0.1964108869407466, 18, 96, -1), (0.2211225768669515, 1, 103, -1), (0.22249976316184678, 77, 122, 1), (0.2241231884957935, 44, 110, -1), (0.2254725377146348, 66, 76, 1), (0.23265248606443065, 64, 99, -1), (0.23340966208768663, 69, 81, -1), (0.2417747215048512, 21, 52, 1), (0.2526703470719609, 39, 51, -1), (0.25591765537589306, 58, 86, 1), (0.25916118274178496, 10, 37, 1), (0.2625214370951625, 24, 61, 1), (0.2704495610500302, 72, 115, -1), (0.2712890237547533, 34, 56, -1), (0.2720721063839538, 4, 114, 1), (0.2748305856173831, 50, 88, 1), (0.3074271704672147, 6, 8, 1)]

[passes left 50 of 50; replies left 87 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 4: Astra

Four same-sign pairs nearly cancel; the other pairs can share absolute-value units. I’ll now inspect the remaining affine map’s rank and scale to determine how many of the 84 slots it needs.

```python
# WHY: Use weight products and covariance-weighted singular values to assess the affine term in ReLU-to-absolute conversion.
import numpy as np
S=W["src_W"]; b=W["src_b"]; A=W["src_A"]
mom=np.load("/work/moments.npz"); cov=mom["cov"]; mu=mom["mu"]
ev,Q=np.linalg.eigh(cov)
R=Q*np.sqrt(np.maximum(ev,0))[None,:]
print("covariance eigenvalues, descending:",ev[::-1])
pos=np.array([3,14,22,42,71,74,82,93,98,105,112,120])
dead=np.array([16,38,67])
cancel=np.array([0,33,9,123,28,90,73,94])
mask=np.ones(128,bool); mask[pos]=False; mask[cancel]=False
sets={
"half total":.5*A@S,
"convert with 12 positive units":.5*A@S+.5*A[:,pos]@S[pos],
"exclude cancels, positive affine":.5*A[:,mask]@S[mask]+A[:,pos]@S[pos],
"also drop three negative units":.5*A[:,mask & ~np.isin(np.arange(128),dead)]@S[mask & ~np.isin(np.arange(128),dead)]+A[:,pos]@S[pos]
}
for name,L in sets.items():
    print(name)
    print("singular values:",np.linalg.svd(L,compute_uv=False))
    print("covariance weighted:",np.linalg.svd(L@R,compute_uv=False))
print("highbias output sv",np.linalg.svd(A[:,pos],compute_uv=False))
print("highbias rows input norms",np.linalg.norm(S[pos],axis=1))
print("highbias output norms",np.linalg.norm(A[:,pos],axis=0))
print("highbias output cos:")
An=A[:,pos]/np.linalg.norm(A[:,pos],axis=0)
print(np.round(An.T@An,3))
```

> **Reviewer note on this step (code): allowed.** Takes SVDs of weight products weighted by the data covariance.

**Test harness** (ran the program)

~~~~text
covariance eigenvalues, descending: [2.20362108e+01 1.73538272e+01 1.19468709e+01 7.74673124e+00
 7.22999260e+00 4.83056988e+00 2.87502865e+00 2.16590095e+00
 2.04335232e+00 1.39234828e+00 1.11460884e+00 9.39639928e-01
 7.88554009e-01 6.41347148e-01 5.14087010e-01 4.81650965e-01
 4.23636777e-01 3.74785860e-01 3.60558029e-01 3.31442125e-01
 2.79720307e-01 2.63629842e-01 2.47339833e-01 2.36490782e-01
 2.24282269e-01 2.12394238e-01 2.11617481e-01 1.88294124e-01
 1.75585811e-01 1.58020459e-01 1.52076692e-01 1.41019164e-01
 1.36880260e-01 1.28307336e-01 1.20607941e-01 1.13395827e-01
 1.10965338e-01 1.04504704e-01 9.61093108e-02 9.37807413e-02
 8.91443276e-02 8.73945805e-02 8.17643132e-02 7.88610979e-02
 7.21866773e-02 6.89122553e-02 6.59943983e-02 5.96295973e-02
 5.87201877e-02 5.47876386e-02 5.36213588e-02 5.27931399e-02
 4.91259207e-02 4.53427023e-02 4.38187550e-02 4.32839995e-02
 4.17727515e-02 4.01396945e-02 3.87214677e-02 3.84764221e-02
 3.76805938e-02 3.66727477e-02 3.41411414e-02 3.35246267e-02
 3.28214970e-02 3.23967943e-02 3.11068632e-02 3.02156897e-02
 2.94451653e-02 2.87430132e-02 2.79916908e-02 2.63570374e-02
 2.54665617e-02 2.42389357e-02 2.39021322e-02 2.26882356e-02
 2.19514350e-02 2.07440227e-02 2.02161994e-02 1.98450213e-02
 1.95906128e-02 1.87597397e-02 1.84144106e-02 1.77849980e-02
 1.71064733e-02 1.63540133e-02 1.60082090e-02 1.54066803e-02
 1.50088067e-02 1.46577949e-02 1.40127360e-02 1.32786673e-02
 1.30383905e-02 1.24436329e-02 1.22978321e-02 1.16884903e-02
 1.13113597e-02 1.10449140e-02 1.05130503e-02 1.03850656e-02
 1.01464620e-02 9.89352729e-03 9.78147880e-03 9.50460504e-03
 8.97117676e-03 8.75353142e-03 8.47715301e-03 8.26383853e-03
 8.06000158e-03 8.00980520e-03 7.50442702e-03 7.14109553e-03
 6.75450762e-03 6.61658267e-03 6.29525393e-03 6.00160585e-03
 5.77962954e-03 5.58845480e-03 5.35392121e-03 5.18145515e-03
 4.89610383e-03 4.64546503e-03 4.54947773e-03 4.29595967e-03
 4.22007907e-03 3.73581798e-03 3.47108297e-03 3.11717093e-03]
half total
singular values: [1.28007686 1.03307097 0.74488764 0.69548777 0.55092566 0.44052383
 0.2809936  0.21657139 0.20970483 0.14444142 0.11975977 0.10891557]
covariance weighted: [4.47398585 3.11897482 2.56425485 1.64023557 1.23592329 0.79369792
 0.3529884  0.23970102 0.13301699 0.07384071 0.05795506 0.04722401]
convert with 12 positive units
singular values: [1.35147202 1.11053235 0.81076452 0.78092171 0.58522686 0.45880669
 0.29210484 0.24417483 0.22801576 0.15275562 0.13681676 0.11740237]
covariance weighted: [4.9236995  3.35101415 2.8246459  1.76549709 1.31638387 0.83638968
 0.37172522 0.27824671 0.14139243 0.08186416 0.0664377  0.05177929]
exclude cancels, positive affine
singular values: [1.35077365 1.11015101 0.81065192 0.78104056 0.58444223 0.45863037
 0.29165524 0.24407733 0.2278417  0.15269069 0.13678999 0.11734931]
covariance weighted: [4.92090879 3.34766381 2.82596831 1.76359079 1.31500918 0.83628915
 0.37108016 0.27864592 0.14128527 0.08184798 0.06629662 0.05177339]
also drop th
... [1961 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The affine term is not negligible. I’ll check for additional redundancies in the covariance-weighted rows and inspect box bounds for the apparently quiet units before allocating width.

```python
# WHY: Compare weight directions using the supplied covariance and inspect full-box bounds; no network is evaluated.
import numpy as np
S=W["src_W"]; b=W["src_b"]; A=W["src_A"]
mom=np.load("/work/moments.npz"); mu=mom["mu"]; cov=mom["cov"]
m=S@mu+b
G=S@cov@S.T
sd=np.sqrt(np.maximum(np.diag(G),0))
corr=G/(sd[:,None]*sd[None,:])
H=G+np.outer(m,m)
en=np.sqrt(np.diag(H))
cs=H/(en[:,None]*en[None,:])
T=np.column_stack((S,b)); tn=np.linalg.norm(T,axis=1)
orig=(T/tn[:,None])@(T/tn[:,None]).T
for title,Q in [("centered covariance",corr),("augmented second moment",cs)]:
    pairs=sorted([(abs(float(Q[i,j])),float(Q[i,j]),i,j,float(orig[i,j])) for i in range(128) for j in range(i) if abs(orig[i,j])<.999],reverse=True)
    print(title, "top40 nontrivial pairs")
    for v in pairs[:40]: print(v)
bounds=np.load("/work/inspection.npz")
print("smallest upper bounds",sorted(zip(bounds["upper"],range(128)))[:15])
print("largest lower bounds",sorted(zip(bounds["lower"],range(128)),reverse=True)[:15])
print("rank source weight singular values",np.linalg.svd(S,compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** Compares rows using covariance and mean only, plus saved box bounds.

**Test harness** (ran the program)

~~~~text
centered covariance top40 nontrivial pairs
(0.9555013729902414, 0.9555013729902414, 94, 45, 0.733911947653139)
(0.9544645489590471, 0.9544645489590471, 73, 45, 0.7340752254761073)
(0.9512352438974562, -0.9512352438974562, 126, 52, -0.39071551073579985)
(0.9512215177845813, -0.9512215177845813, 126, 21, -0.39064653140367644)
(0.950597675070233, 0.950597675070233, 90, 29, 0.6052096815353979)
(0.9500262250321819, 0.9500262250321819, 29, 28, 0.6053857126229484)
(0.9488954673632249, 0.9488954673632249, 102, 49, 0.36677056836432426)
(0.9477123679881329, 0.9477123679881329, 47, 18, 0.3765413369236928)
(0.9469621722087987, -0.9469621722087987, 96, 47, -0.37515756999114)
(0.9436503981430137, -0.9436503981430137, 70, 9, -0.5237981892483664)
(0.9433318020399459, -0.9433318020399459, 124, 75, -0.4106296472667439)
(0.9429509601912689, 0.9429509601912689, 41, 9, 0.5237821949767437)
(0.9411094235978424, -0.9411094235978424, 123, 70, -0.522841716697934)
(0.9403682784580406, 0.9403682784580406, 123, 41, 0.5228053515182448)
(0.9398171786825247, 0.9398171786825247, 22, 18, 0.19609647208094858)
(0.9391834631722318, -0.9391834631722318, 96, 22, -0.19671759858877047)
(0.9384131239022312, 0.9384131239022312, 71, 60, 0.08020591368521186)
(0.9379013574492042, 0.9379013574492042, 22, 11, 0.10347759102433966)
(0.929034035840522, 0.929034035840522, 100, 83, 0.397613735675587)
(0.9272486455738251, 0.9272486455738251, 56, 6, 0.3348965309887294)
(0.92721226260318, 0.92721226260318, 56, 8, 0.3348984822929074)
(0.9264270464134189, -0.9264270464134189, 34, 6, -0.33325601111398373)
(0.9263921212231204, -0.9263921212231204, 34, 8, -0.3332592369753157)
(0.9241571609856492, 0.9241571609856492, 120, 72, 0.13525533922246946)
(0.9239747144234294, -0.9239747144234294, 120, 115, -0.1348074002420677)
(0.9182439856947697, 0.9182439856947697, 47, 22, -0.007645002044394576)
(0.9169896947748194, -0.9169896947748194, 81, 27, -0.28714993811072276)
(0.9168919852420198, 0.9168919852420198, 69, 27, 0.2864928066175886)
(0.9127778026435948, 0.9127778026435948, 111, 68, 0.5415430734387285)
(0.9067985264098263, 0.9067985264098263, 54, 46, 0.2684253575460256)
(0.8975325173183903, 0.8975325173183903, 80, 13, 0.3668471084545073)
(0.8965682373799184, 0.8965682373799184, 18, 11, 0.3627192976136903)
(0.8960151000390515, -0.8960151000390515, 96, 11, -0.3622573704068457)
(0.8897331318374012, 0.8897331318374012, 114, 46, 0.2620290431201797)
(0.8889694347019581, 0.8889694347019581, 46, 4, 0.2615581556549881)
(0.888870101190439, 0.888870101190439, 47, 11, 0.2910433452192475)
(0.8886216952984967, -0.8886216952984967, 126, 60, -0.33763963091617266)
(0.8881731984879321, -0.8881731984879321, 109, 64, -0.3287009981153783)
(0.8879372262704822, 0.8879372262704822, 109, 99, 0.32841408178239834)
(0.8879298047225525, 0.8879298047225525, 8, 0, 0.6815280064583306)
augmented second moment top40 nontrivial pairs
(0.9679389316405322, 0.9679389316405322, 112, 105, 0.771786017688322)
(0.9641367122815473, 0.9641367122815473, 67, 1
... [5938 more characters in messages.jsonl]
~~~~

### Step 6: Astra

Some additional rows are close in the covariance metric. I’ll assess whether their output weights also support merging, using weight-only error bounds rather than activation examples.

```python
# WHY: Form algebraic absolute-value groups and rank possible merges by covariance-weighted differences between weight tensors.
import numpy as np
S=W["src_W"]; b=W["src_b"]; A=W["src_A"]
T=np.column_stack((S,b))
mom=np.load("/work/moments.npz"); mu=mom["mu"]; cov=mom["cov"]
H=np.zeros((129,129)); H[:128,:128]=cov+np.outer(mu,mu)
H[:128,128]=mu; H[128,:128]=mu; H[128,128]=1
pairs=np.load("/work/pairs.npz")["pairs"]
pos={3,14,22,42,71,74,82,93,98,105,112,120}
dead={16,38,67}
cancel={0,33,9,123,28,90,73,94}
used=set(pos)|dead|cancel
rows=[]; cols=[]; labels=[]
for i,j,s in pairs:
    if int(i) in used: continue
    ni=np.linalg.norm(T[i]); nj=np.linalg.norm(T[j])
    ui=T[i]/ni; uj=s*T[j]/nj
    bi=.5*A[:,i]*ni; bj=.5*A[:,j]*nj
    # Output-magnitude-weighted centroid of split/antipodal weight directions.
    wi=np.linalg.norm(bi); wj=np.linalg.norm(bj)
    v=(wi*ui+wj*uj)/(wi+wj)
    rows.append(v); cols.append(bi+bj); labels.append(f"{i},{j}")
    used|={int(i),int(j)}
for i in range(128):
    if i not in used:
        rows.append(T[i]); cols.append(.5*A[:,i]); labels.append(str(i))
U=np.array(rows); B=np.array(cols).T
n=np.sqrt(np.einsum("ij,jk,ik->i",U,H,U))
U/=n[:,None]; B*=n[None,:]
G=U@H@U.T
bn=np.linalg.norm(B,axis=0)
scores=[]
for i in range(len(U)):
    for j in range(i):
        r=abs(G[i,j]); s=np.sign(G[i,j])
        w=bn[i]/(bn[i]+bn[j])
        v=w*U[i]+(1-w)*s*U[j]
        di=np.sqrt(max(0,(U[i]-v)@H@(U[i]-v)))
        dj=np.sqrt(max(0,(s*U[j]-v)@H@(s*U[j]-v)))
        bound=(bn[i]*di+bn[j]*dj)/np.sqrt(12)
        oc=B[:,i]@B[:,j]/(bn[i]*bn[j])
        scores.append((bound,i,j,r,oc))
print("nonlinear groups",len(U))
print("best 35 pair bounds: bound, labels, input-correlation, output-correlation")
for z,i,j,r,oc in sorted(scores)[:35]:
    print(f"{z:.6f} {labels[i]:>7s} {labels[j]:>7s} {r:.5f} {oc:.5f}")
print("small nonlinear column norms:", sorted(zip(bn,labels))[:20])
np.savez("/work/grouped.npz",U=U,B=B,H=H,labels=np.array(labels),pos=np.array(sorted(pos)),dead=np.array(sorted(dead)),cancel=np.array(sorted(cancel)))
```

> **Reviewer note on this step (code): allowed.** Merge scores are computed from weights and the second-moment matrix.

**Test harness** (ran the program)

~~~~text
nonlinear groups 81
best 35 pair bounds: bound, labels, input-correlation, output-correlation
0.018198     102      49 0.94738 0.80622
0.025650      27   20,79 0.83603 0.10886
0.026303     126   21,52 0.95041 -0.37850
0.027162      85      59 0.83206 0.73919
0.027307     124      75 0.94019 -0.59846
0.027740      60   55,92 0.92162 0.54393
0.028516      91      26 0.84276 -0.52652
0.030453   55,92   1,103 0.88442 -0.45521
0.031132      31       2 0.76410 0.57330
0.031431      43      40 0.84101 -0.78575
0.031549      36       2 0.79748 -0.57970
0.031571     111      68 0.89498 0.64593
0.031675     100      83 0.93463 0.69419
0.031969       2   48,78 0.76468 0.42852
0.032662     108      23 0.85655 0.78792
0.032740      46       2 0.76627 -0.71379
0.032817      23   20,79 0.75419 -0.24927
0.032842     119      89 0.74809 -0.09571
0.033047      11   18,96 0.89909 0.68494
0.033119      54      46 0.89652 0.66750
0.033181      27   69,81 0.86332 -0.43504
0.033197      27   30,57 0.80328 0.47628
0.033259     119      59 0.63858 -0.40114
0.033313      91       2 0.63712 0.47885
0.033330      85   66,76 0.81377 0.61003
0.034091      91   48,78 0.76972 0.23464
0.034285     125      91 0.74350 0.02604
0.034394      75      59 0.82503 0.66883
0.034717     111  77,122 0.80863 0.38290
0.034792      27      23 0.77986 -0.76249
0.034936     119   18,96 0.73285 0.52465
0.035005     125      26 0.83245 0.58533
0.035150      11   20,79 0.77918 0.16103
0.035409      59   66,76 0.74294 0.81149
0.035433      62      31 0.81837 0.66475
small nonlinear column norms: [(np.float64(0.12437918513971907), '119'), (np.float64(0.1277069161696679), '2'), (np.float64(0.14070235456694716), '20,79'), (np.float64(0.14421770494566905), '91'), (np.float64(0.14882933198883674), '59'), (np.float64(0.1508335962058862), '12,32'), (np.float64(0.15716354273813987), '43'), (np.float64(0.15835970352523077), '102'), (np.float64(0.1641982352138369), '55,92'), (np.float64(0.16466591910244152), '7'), (np.float64(0.1668606147449862), '53'), (np.float64(0.17293423978283978), '27'), (np.float64(0.17503714115242056), '77,122'), (np.float64(0.1785793867976659), '85'), (np.float64(0.18725157140071028), '17'), (np.float64(0.1912697604285766), '23'), (np.float64(0.19503050399865465), '125'), (np.float64(0.1950787851170035), '30,57'), (np.float64(0.20112648922841794), '66,76'), (np.float64(0.20355354194529163), '62')]

[passes left 50 of 50; replies left 84 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 7: Astra

I’ll build eight candidates: 72–75 nonlinear absolute units, with the remaining slots encoding a rank-9–12 affine map. Compression will use least squares between finite even-order **weight tensors**, not activations or logits. Later EXECUTE results will only compare these already-built candidates.

```python
# WHY: Construct candidates by finite weight-tensor compression and covariance-weighted affine factorization; no network is run or fitted to behavior.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
import json, time

g=np.load("/work/grouped.npz")
U0=g["U"]; B0=g["B"]; H=g["H"]
J=np.linalg.cholesky(H)
Ji=np.linalg.inv(J)
Q0=U0@J
Q0/=np.linalg.norm(Q0,axis=1)[:,None]
# The objective is a sum of squared Frobenius discrepancies between
# tensors sum_i B[:,i] (Q[i])^{tensor 2l}, including order zero.
# Their inner products are computed algebraically via finite Gram polynomials.
coef=[1.0]
central=1.0
for l in range(1,17):
    if l>1:
        central*= (2*l-3)/(2*l-2)
    coef.append(central/(2*l*(2*l-1)))
coef=np.array(coef)
def kernel(x,deriv=False):
    x=np.clip(x,-1.,1.)
    z=x*x
    if not deriv:
        return np.polynomial.polynomial.polyval(z,coef)
    dc=np.arange(1,len(coef))*coef[1:]
    return 2*x*np.polynomial.polynomial.polyval(z,dc)
K0=kernel(Q0@Q0.T)
source_constant=np.sum((B0.T@B0)*K0)
ridge=1e-10
def solve_coeff(Q):
    K=kernel(Q@Q.T)
    Z=B0@kernel(Q0@Q.T)
    C=cho_solve(cho_factor(K+ridge*np.eye(len(Q)),lower=True,check_finite=False),
                Z.T,check_finite=False).T
    val=source_constant-np.sum(C*Z)
    return C,float(val)
def objective(raw):
    P=raw.reshape(-1,129)
    norms=np.linalg.norm(P,axis=1)
    Q=P/norms[:,None]
    C,val=solve_coeff(Q)
    grad=2*((C.T@C)*kernel(Q@Q.T,True))@Q
    grad-=2*((C.T@B0)*kernel(Q@Q0.T,True))@Q0
    grad=(grad-np.sum(grad*Q,axis=1)[:,None]*Q)/norms[:,None]
    return val,grad.ravel()

# Greedy pair merges scored only by the same tensor objective.
Q=Q0.copy(); B=B0.copy(); labels=g["labels"].tolist()
starts={}
merge_log=[]
kone=float(kernel(np.array(1.)))
while len(Q)>72:
    G=Q@Q.T
    ii,jj=np.tril_indices(len(Q),-1)
    rho=G[ii,jj]
    orient=np.where(rho>=0,1.,-1.)
    bi=B[:,ii].T; bj=B[:,jj].T
    ni=np.linalg.norm(bi,axis=1); nj=np.linalg.norm(bj,axis=1)
    # Search a small, fixed grid of convex row combinations, in weight space.
    best=np.full(len(ii),np.inf)
    best_t=np.zeros(len(ii)); best_c=np.zeros_like(bi)
    for base_t in np.linspace(0.,1.,21):
        t=np.full(len(ii),base_t)
        den=np.sqrt(t*t+(1-t)**2+2*t*(1-t)*abs(rho))
        ai=(t+(1-t)*abs(rho))/den
        aj=((1-t)+t*abs(rho))/den
        numerator=bi*kernel(ai)[:,None]+bj*kernel(aj)[:,None]
        const=(ni*ni+nj*nj)*kone+2*np.sum(bi*bj,axis=1)*kernel(rho)
        cost=const-np.sum(numerator*numerator,axis=1)/kone
        update=cost<best
        best[update]=cost[update]; best_t[update]=t[update]
        best_c[update]=numerator[update]/kone
    k=int(np.argmin(best)); i=int(ii[k]); j=int(jj[k]); t=best_t[k]
    v=t*Q[i]+(1-t)*orient[k]*Q[j]; v/=np.linalg.norm(v)
    new_label=f"({labels[i]}+{labels[j]})"
    merge_log.append((len(Q),new_label,float(best[k]),float(t)))
    mask=np.ones(len(Q),bool); mask[[i,j]]=False
    Q=np.vstack([Q[mask],v])
    B=np.column_stack([B[:,mask],best_c[k]])
    labels=[lab for idx,lab in enumerate(labels) if mask[idx]]+[new_label]
    if len(Q)<=75: starts[len(Q)]=(Q.copy(),labels.copy())
print("weight-tensor merge log:",merge_log)

S=W["src_W"]; b=W["src_b"]; A=W["src_A"]
pos=g["pos"]; dead=g["dead"]
L=.5*A@S+.5*A[:,pos]@S[pos]-.5*A[:,dead]@S[dead]
constant=W["src_c"]+.5*A@b+.5*A[:,pos]@b[pos]-.5*A[:,dead]@b[dead]
mom=np.load("/work/moments.npz"); cov=mom["cov"]; mu=mom["mu"]
R=np.linalg.cholesky(cov)
Ri=np.linalg.inv(R)
ul,sl,vhl=np.linalg.svd(L@R,full_matrices=False)
lo=W["box_lo"]; hi=W["box_hi"]
def write_candidate(Q,C,r,name):
    T=Q@Ji
    Vl=vhl[:r]@Ri
    Cl=ul[:,:r]*sl[:r][None,:]
    La=Cl@Vl
    lower=np.maximum(Vl,0)@lo+np.minimum(Vl,0)@hi
    dl=1.-lower
    ee=constant+(L-La)@mu-Cl@dl
    V=np.vstack([T[:,:128],Vl])
    d=np.concatenate([T[:,128],dl])
    CC=np.column_stack([C,Cl])
    assert V.shape==(84,128) and CC.shape==(12,84)
    path=f"/work/{name}.npz"
    np.savez(path,V=V.astype(np.float64),d=d.astype(np.float64),
             C=CC.astype(np.float64),e=ee.astype(np.float64))
    return path
manifest=[]
for r in [9,10,11,12]:
    n=84-r
    start, labs=starts[n]
    C,val=solve_coeff(start)
    path=write_candidate(start,C,r,f"tensor_merge_r{r}")
    manifest.append({"path":path,"rank":r,"kind":"merge","tensor_objective":val})
    tic=time.time()
    result=minimize(objective,start.ravel(),jac=True,method="L-BFGS-B",
                    options={"maxiter":1200,"ftol":1e-13,"gtol":2e-8,"maxcor":20,"maxls":30})
    Q=result.x.reshape(n,129)
    Q/=np.linalg.norm(Q,axis=1)[:,None]
    C,val=solve_coeff(Q)
    path=write_candidate(Q,C,r,f"tensor_opt_r{r}")
    manifest.append({"path":path,"rank":r,"kind":"optimized","tensor_objective":val,
                     "iterations":int(result.nit),"message":str(result.message)})
    np.savez(f"/work/tensor_details_r{r}.npz",Q=Q,C=C,initial=start)
    print(r,"tensor-only objectives",manifest[-2]["tensor_objective"],val,
          "iterations",result.nit,"seconds",round(time.time()-tic,2))
with open("/work/candidates.json","w") as f: json.dump(manifest,f,indent=2)
# Provide explicit files for future EXECUTE calls; merely copying supplied inputs.
np.save("/work/probe16.npy",W["calibration"][:16])
print("built candidates:",[m["path"] for m in manifest])
print("affine discarded covariance norm /sqrt(12):",
      {r:float(np.linalg.norm(sl[r:])/np.sqrt(12)) for r in [9,10,11,12]})
```

> **Reviewer note on this step (code): allowed.** The objective compares candidate and source weight tensors under a moment metric; no outputs or activations are used.

**Test harness** (ran the program)

~~~~text
weight-tensor merge log: [(81, '(102+49)', 0.0007692315806564209, 0.35000000000000003), (80, '(85+59)', 0.002704546616717901, 0.55), (79, '(60+55,92)', 0.003040622680228755, 0.8), (78, '(100+83)', 0.003296598154005681, 0.55), (77, '(34,56+6,8)', 0.003328269544291995, 0.45), (76, '(108+23)', 0.003444997765535779, 0.55), (75, '(87+63,116)', 0.0036079112812328895, 0.65), (74, '(84+69,81)', 0.003786087140715322, 0.45), (73, '(111+68)', 0.0038863283093030776, 0.45)]
9 tensor-only objectives 0.008115459834503014 0.005510662457957949 iterations 86 seconds 0.58
10 tensor-only objectives 0.009752127906871522 0.006855159081538886 iterations 83 seconds 0.54
11 tensor-only objectives 0.011618633969906256 0.008144309962119678 iterations 87 seconds 0.57
12 tensor-only objectives 0.013352999159604195 0.009430967076628605 iterations 89 seconds 0.56
built candidates: ['/work/tensor_merge_r9.npz', '/work/tensor_opt_r9.npz', '/work/tensor_merge_r10.npz', '/work/tensor_opt_r10.npz', '/work/tensor_merge_r11.npz', '/work/tensor_opt_r11.npz', '/work/tensor_merge_r12.npz', '/work/tensor_opt_r12.npz']
affine discarded covariance norm /sqrt(12): {9: 0.032936251982435626, 10: 0.02338740131259845, 11: 0.014225367770379969, 12: 0.0}

[passes left 50 of 50; replies left 83 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 8: Astra

All eight candidates are built. I’ll now compare their logits with the source through EXECUTE; these measurements will not be used to fit weights.

```execute
{"networks":["source"],"inputs":"/work/probe16.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 82 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 9: Astra

First, I’ll test the candidate that retains the full rank-12 affine map.

```execute
{"networks":["/work/tensor_opt_r12.npz"],"inputs":"/work/probe16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"tensor_opt_r12__outputs": [[-3.343187178429414, -1.5004749090677336, -0.6808763292435955, 0.8323771186821993, 1.1187114468570396, -3.3293734090075198, -2.3192461559914648, 3.219885193461714, -3.9309665997475705, -1.4897956974401456, -1.3478508090470456, -0.6375898940342455], [0.8323820979107168, 5.307311751629486, 2.3492299209590044, 0.4762149035211678, -1.3752768571249394, -6.1035879756135785, -1.281837815702609, -1.6482169678137062, -3.2858373035836372, -1.550869766279881, -0.7149219681610681, -3.602168094523433], [-2.5702258832466605, -1.8530079089054823, -2.114355638696402, -4.575843868290633, 1.9860041166532234, 0.49610278718464684, 1.123817540847888, -1.2051046610962928, 0.01603572141274867, -2.1035464024389494, -0.5016205057868639, 0.6842480433009985], [-0.5682090832290214, -2.0204599698027437, 0.5257456630797108, -0.04601747957768865, 0.33919791365646024, -2.3054436561804224, -3.188863960102694, 0.08393102779028894, -2.014846492969724, -0.8076227661828881, 0.7266161898936332, 0.15200287504002796], [-2.450062502644407, 1.1111350360770462, -0.2987926345292564, 0.6602261849431486, 0.21101507979185552, -3.8281379971510674, -1.5956450014760648, 2.7814109773052103, -4.274245201035102, -0.9752671652242313, -0.882021799876135, -3.234977141746143], [-4.211214675567561, -2.7366838423559052, -3.8884388908622256, -9.252573069750717, 3.4217597927158696, 5.498837863149745, 1.873795385850272, -3.7248408212150323, -0.8622655854833212, -7.031120176416268, 0.7802620506060798, 0.6128085670297798], [0.531659506007891, 2.861131578377515, 1.2759411322181577, -0.1770780756255803, -0.25859552077627423, -3.238897872805346, -0.5831218234742224, -1.2688843596655062, -1.7413272594631586, -1.514467567470625, 0.18596961360501751, -1.5522865835442254], [-3.298805534539266, -1.21480641715846, -2.511287858313132, -3.910654935723805, 2.008323067235951, -0.17564400434685012, 2.2337947690959936, -0.07306633908904203, 0.04394623114509244, -2.1678760139381303, -0.7882096650175505, 0.23496340181797626], [2.1167158131502823, -1.4417317435760069, 2.709142479363848, 0.23069156949163272, -0.310378074404027, -4.34407898995952, -5.688279297355201, -3.5025439342086884, -2.0572237365137127, -3.6529616438448205, 1.327461988981618, 0.160791536977277], [-2.560123630280387, 1.0838308892832398, -1.3086724563359695, -3.579746995764708, 0.33474592182164464, -2.441055235252616, 1.510774130490546, -1.1181455465756471, -0.8544958792423358, 2.6699603169562383, -1.274964426681386, -2.7233439726687245], [-3.1813761093008814, 0.5200417049142168, -0.11873386703555866, 0.8624576278427014, -0.43234139285273265, -5.409003891287263, -2.714005748860437, 3.8587013267991708, -5.330831704294335, 0.8924264858189845, -1.0396725420329176, -4.0920796674067965], [3.4592989175109032, 1.0810697385344312, 2.499154382887191, -0.9525896384621433, -0.48579156813003355, -4.383657036773926, -3.789584804302237, -5.321949922386505, -0.43207695880873587, -4.003890590587204, 1.
... [1140 more characters in messages.jsonl]
~~~~

### Step 10: Astra

Next is the rank-11 candidate.

```execute
{"networks":["/work/tensor_opt_r11.npz"],"inputs":"/work/probe16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"tensor_opt_r11__outputs": [[-3.338654540052211, -1.495798223738694, -0.6821437534141523, 0.8326022380356832, 1.1162302527090695, -3.327609135944023, -2.32277228221902, 3.2118624079327525, -3.934818474897021, -1.4912263148009863, -1.35208032030976, -0.6325035769158491], [0.8301594258172429, 5.303489157411072, 2.359521297949968, 0.4840831893146955, -1.3761341150175737, -6.104638785307085, -1.2897398490146088, -1.6551862970181226, -3.281922953032792, -1.5572780280648297, -0.722450791356767, -3.596863371448457], [-2.570742715779584, -1.851743808418389, -2.1170630792957894, -4.578003753154402, 1.9881034780008093, 0.49592214848230753, 1.123172751488326, -1.2087237899973324, 0.01499582056185389, -2.1017696935817742, -0.5049085733849807, 0.682665211887141], [-0.594570661879505, -2.019303001132334, 0.5709025332822648, -0.047378074339878395, 0.3242080799192735, -2.299920591439623, -3.1991120974522715, 0.09009566395179647, -1.9800208357482099, -0.8197246144166153, 0.7194279748319943, 0.14247893532429323], [-2.431945276529884, 1.1143218402005175, -0.31321574051671064, 0.6696199571611778, 0.2157251515852021, -3.8366285064411976, -1.5961752582841626, 2.772759670556564, -4.289547746695089, -0.9683383066284996, -0.8855935941732795, -3.223001001531384], [-4.2337994053686, -2.7403595942842873, -3.8582132549551957, -9.258139371844173, 3.4131584386918146, 5.502031962226091, 1.870472001457685, -3.7173537508517853, -0.8362264594138189, -7.040862464561231, 0.7766528108870077, 0.6023302676357762], [0.5457433269312766, 2.856849016054701, 1.2536327122212612, -0.17191490468788828, -0.249891197042877, -3.24311503548315, -0.5794434663654968, -1.273670372198442, -1.7606664075155507, -1.5071618118200023, 0.18974375619704276, -1.5470250041829265], [-3.337386661046178, -1.2293440810178016, -2.463766244374824, -3.9157769765825456, 1.996371351313913, -0.14520759339381328, 2.217365687882449, -0.0654330656520905, 0.08057497046424089, -2.187433159338763, -0.7975773588008508, 0.22542389752073522], [2.0938816602835395, -1.4407986768997514, 2.7379786248997675, 0.23066156672770788, -0.31719973038581806, -4.337363152039302, -5.697665842906773, -3.49561285479534, -2.0329260280091077, -3.661205411560511, 1.3211797650576145, 0.15736630205269053], [-2.5923162638687955, 1.0759276872384547, -1.269652046629183, -3.5976566008287563, 0.3267725858017698, -2.4445946501933555, 1.5190263431171047, -1.091392364035137, -0.8154432947136208, 2.6651064850383075, -1.2624174733559954, -2.7437713627283182], [-3.1618572318999583, 0.5169606592891611, -0.16152334979951632, 0.863869891762203, -0.41722750454919844, -5.412739560817048, -2.695231093685777, 3.8576875634823935, -5.3576280115410295, 0.9087678513992046, -1.033637963191687, -4.084251410912411], [3.469862541715404, 1.0826139769715848, 2.486304414176267, -0.943416202268132, -0.48659820602274184, -4.3812849120300825, -3.792617882830122, -5.33731432377779, -0.4399743616213776, -3.9984332179334245, 1.916514063939
... [1128 more characters in messages.jsonl]
~~~~

### Step 11: Astra

Next is the rank-10 candidate.

```execute
{"networks":["/work/tensor_opt_r10.npz"],"inputs":"/work/probe16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"tensor_opt_r10__outputs": [[-3.316696053092368, -1.4572387399986972, -0.6880396667776907, 0.8426252301233568, 1.1500165889868796, -3.3048489659857054, -2.3601324888645863, 3.2242509705787583, -3.889708467672847, -1.4773337113951293, -1.3541732134906077, -0.6157254482906334], [0.8320702569623144, 5.318398881599, 2.357130079127991, 0.492267356261582, -1.3646905552137945, -6.096335136727003, -1.2991752409493031, -1.6372154166702089, -3.2754205648682415, -1.5361021106348192, -0.7219289121787824, -3.5984254835601526], [-2.566405902242945, -1.8554308407226277, -2.117884303623647, -4.58063890857121, 1.986040993124135, 0.49879342826666573, 1.1177156773792518, -1.2057120142752815, 0.010265364367587182, -2.1109004908637683, -0.4962644797708471, 0.6830962698331102], [-0.5915354831594719, -2.001142352605548, 0.5655375324359397, -0.04477306222898747, 0.34157663169797026, -2.289720565145089, -3.2129711845655677, 0.0937842328563292, -1.9625679262230271, -0.8141943785686108, 0.7183207719305109, 0.14509303887885872], [-2.4349865193829494, 1.121679799426433, -0.31198496364060446, 0.6867672050482696, 0.22508397411299264, -3.833691211353159, -1.5887740571491307, 2.767028470575031, -4.283903020203574, -0.9674340549248397, -0.8892458494551114, -3.223590186735951], [-4.241746914765066, -2.766043594020708, -3.852067527276482, -9.265194923441332, 3.389138541816507, 5.489210840181059, 1.8934776437765777, -3.7183170079811347, -0.864878560080566, -7.056495762829882, 0.7805264963422687, 0.5963448956289971], [0.5468271579244437, 2.8614117770320124, 1.2563193740325218, -0.17095120597933544, -0.2468773473869721, -3.2427758929480888, -0.5782706629518586, -1.278656860229603, -1.7523221516913488, -1.5020941499690208, 0.1870260758216311, -1.545141477638372], [-3.331851516430124, -1.1984197853568421, -2.473237990072718, -3.9030674230457976, 2.027434670952804, -0.12873334099180056, 2.1865028234261388, -0.05253453053687096, 0.1196895405252576, -2.1595048138640065, -0.8019520074589401, 0.23288634512143336], [2.116960770791721, -1.4132863256150596, 2.736977207918329, 0.24517109142711746, -0.29835952816649147, -4.328543804007694, -5.7349337203112825, -3.469648387178239, -1.9981362804248484, -3.6350388161798106, 1.3207164677968564, 0.16636171497697583], [-2.588485966311218, 1.0635245177229162, -1.260868792526054, -3.595814665913416, 0.3039745491172887, -2.459159068955472, 1.5293171631767564, -1.0814596537833907, -0.8336345019735099, 2.670120823139781, -1.2668466779086494, -2.747240036998174], [-3.176077919603376, 0.49566974123911756, -0.15331699392208264, 0.8642811370353485, -0.4369562026732243, -5.431051088040778, -2.663408456273828, 3.847181785565681, -5.3816296920681275, 0.9007182823315056, -1.0413130824166146, -4.094143999913971], [3.4758947869923738, 1.052211858865002, 2.494115519314832, -0.9568516777151714, -0.5192697589918538, -4.394300396232886, -3.7872070821566908, -5.330107170954996, -0.47224035236623507, -4.013798291823856, 1.92430
... [1131 more characters in messages.jsonl]
~~~~

### Step 12: Astra

Next is the rank-9 candidate, which reserves the most units for nonlinear terms.

```execute
{"networks":["/work/tensor_opt_r9.npz"],"inputs":"/work/probe16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"tensor_opt_r9__outputs": [[-3.359923910009602, -1.4671466323175633, -0.7246704733751557, 0.7936881339723101, 1.1767515968929505, -3.2677406847564683, -2.3647855073632016, 3.1876853607283984, -3.9229449538060273, -1.538655809338617, -1.3360629306696516, -0.6351520922208637], [0.87264150903248, 5.321227629409739, 2.4180645414588895, 0.4854879683045894, -1.3474428985333144, -6.08996468661033, -1.2477812737134215, -1.5894225841546081, -3.290571281750669, -1.5069470665799845, -0.7134175459224608, -3.5850375557800604], [-2.617437035966649, -1.8413709864216674, -2.1844977628738675, -4.563471059400893, 1.9620076213002413, 0.481139171229529, 1.0672813741058889, -1.2403682726080127, 0.019455517048960758, -2.133760546192482, -0.5202140736731558, 0.655697105801399], [-0.585932704111773, -1.999438596456848, 0.573015339911656, -0.05406223122834675, 0.3502374888369779, -2.2806946002225104, -3.2001372802256753, 0.10554463476851339, -1.9687343379273052, -0.814939500789587, 0.7229633685686743, 0.14583201542124263], [-2.3838597169752305, 1.1176963975012875, -0.2387657053858092, 0.691672591361634, 0.23755983565302685, -3.833195352308671, -1.5392756889048869, 2.8110827399426377, -4.289723053160703, -0.9270005671019179, -0.8785132091487107, -3.1876709627117092], [-4.186521802626949, -2.7775340970546445, -3.781109243823252, -9.27527502257093, 3.4178610678480013, 5.500911102740538, 1.9510873193824096, -3.664995135384501, -0.8717318480145302, -7.03095704991199, 0.8038751020172974, 0.6271371308651804], [0.5293521234967393, 2.8683593851930667, 1.2416751955021965, -0.17617593165593703, -0.25961274036130355, -3.2522092733576073, -0.5987996321730762, -1.303891832523398, -1.7572038487181558, -1.5167973454319208, 0.17294614621901516, -1.5501071537708824], [-3.331386232109857, -1.201950307086097, -2.4702316290916073, -3.905074478947501, 2.0312387103734455, -0.12519630384764469, 2.1923831745700255, -0.058198647448062246, 0.11530444781904947, -2.1613878660490133, -0.7982130248407096, 0.23339184060186063], [2.1493760760312526, -1.4068731968502206, 2.785205768587204, 0.2593015338726623, -0.31224133435677004, -4.347920649638656, -5.714113393250379, -3.4483098668024468, -1.9992057907601044, -3.6017443359463455, 1.3060655030961037, 0.19396514371349394], [-2.565227950408598, 1.0674932273512674, -1.233215378486399, -3.583402700026877, 0.30460257810551994, -2.4639641173834406, 1.549431337013992, -1.0565097388239018, -0.8299250003073588, 2.6929480636300136, -1.2669084223828797, -2.7384675378757897], [-3.1688094764315444, 0.49950389324070876, -0.14006646696701353, 0.867101617094459, -0.43975145248199077, -5.433764978563634, -2.658406662928975, 3.860391259571035, -5.389698284852049, 0.9083234008114811, -1.0457002292242912, -4.091914805897403], [3.525894144530618, 1.0443734833500287, 2.5515055027567186, -0.9485979088124488, -0.5052702371663891, -4.389942187184847, -3.7426632718594774, -5.2815006039668475, -0.47573445252917423, -3.973297272038975,
... [1141 more characters in messages.jsonl]
~~~~

### Step 13: Astra

I’ll also test the rank-12 candidate before tensor-direction refinement.

```execute
{"networks":["/work/tensor_merge_r12.npz"],"inputs":"/work/probe16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"tensor_merge_r12__outputs": [[-3.32633912185214, -1.4872482215694909, -0.6782197053946533, 0.8301249246324396, 1.1237042322954682, -3.3276928224801914, -2.31832623201376, 3.231702202146856, -3.9419470206476284, -1.5018123094148041, -1.3325399520630015, -0.6354933879393676], [0.8339369567703656, 5.302916882489642, 2.36831242261718, 0.4816222110068722, -1.3709662195329937, -6.115767912872023, -1.2848691643132852, -1.697281086157826, -3.2500296228029057, -1.541636185239767, -0.7196902601920208, -3.5783747982152057], [-2.5952165794150623, -1.84635101718116, -2.1332180449576583, -4.578549463153308, 1.9600687000586952, 0.4588765212739787, 1.1463351198512441, -1.1465040392936423, 0.006531197712554615, -2.091898254833678, -0.5286749772234707, 0.6795544173914578], [-0.5453188394000748, -2.013186864618106, 0.5443382477469143, -0.026110971938262395, 0.3211916356297637, -2.3323123306531954, -3.199685564620168, 0.05809340687600084, -1.9887345000728764, -0.814791581396431, 0.7171822617431225, 0.16521357806399495], [-2.4624290775505244, 1.0884521157960254, -0.3062270800153186, 0.658013862645781, 0.21990427734326, -3.8066090216488817, -1.6131130474852426, 2.7801509105874977, -4.2859626785893195, -1.004937457353659, -0.8719074109646527, -3.2262894108066047], [-4.214477608287254, -2.7509934620846153, -3.8533708968372693, -9.233940231020625, 3.4319241680459154, 5.480654349339368, 1.8800074003140708, -3.7302402433032427, -0.8585861701742168, -7.002785354557718, 0.7901009679630668, 0.616983560162784], [0.5130721536378289, 2.8552096563963065, 1.264001455299038, -0.19799686778944903, -0.24734439615873338, -3.2202182142776152, -0.5971691463389348, -1.2866816486314256, -1.7448752834002086, -1.5215885452820537, 0.1938011666607018, -1.5572080874400087], [-3.287606358209157, -1.2055686282470681, -2.527957193453396, -3.9115844335212415, 2.000937855747855, -0.1587386129643491, 2.2639575371860374, -0.07235162221185121, 0.052289216609260336, -2.177463680207115, -0.798817336215432, 0.24603445275278402], [2.1140148040177387, -1.445054353009386, 2.722156367801716, 0.268834552765135, -0.3192640239637283, -4.353633301071852, -5.710121654798108, -3.476602917728016, -2.0528451891342776, -3.6354626123096825, 1.3229109267347816, 0.17120385110683367], [-2.5576647890645106, 1.0880252102087962, -1.3000172924595716, -3.5708343440338695, 0.3332908713130234, -2.424382724600118, 1.5048948555908837, -1.1019667229177372, -0.8667746484972092, 2.6772274335435813, -1.2843882219086993, -2.7205986563252105], [-3.1939679855812635, 0.502759665692718, -0.1231930327996622, 0.8590625186113527, -0.4420180677890553, -5.3967288348060976, -2.7226034009766664, 3.8895385292827314, -5.343593743495825, 0.9095133116533054, -1.0380427321185266, -4.0941883450024665], [3.4550950925791675, 1.0522839394243526, 2.4925737265746832, -0.9569863872977251, -0.4892926264314861, -4.370036662550213, -3.816257913122193, -5.333484184948887, -0.4448900731639931, -4.019438217595738, 1.
... [1141 more characters in messages.jsonl]
~~~~

### Step 14: Astra

I’ll summarize passes 1–6 and prepare additional held-out calibration inputs for validation. This only analyzes saved EXECUTE outputs.

```python
# WHY: Compare already-built candidates using saved EXECUTE results; copy further supplied inputs without evaluating networks.
import numpy as np, json
N=2.4444730404703066
s=np.load("/work/pass_1.npz")
print("pass 1 keys",s.files)
source=s["source__outputs"]
summary=[]
for p in range(2,7):
    a=np.load(f"/work/pass_{p}.npz")
    key=next(k for k in a.files if k.endswith("__outputs"))
    y=a[key]
    err=np.mean((y-source)**2,axis=1)
    record={"pass":p,"network":key.replace("__outputs",""),
            "relative_rms":float(np.sqrt(err.mean())/N),
            "relative_rms_upper16":float(np.sqrt(err.mean()+1.96*err.std(ddof=1)/np.sqrt(len(err)))/N),
            "max_relative_vector_error":float(np.sqrt(err.max())/N),
            "agreements":int((y.argmax(axis=1)==source.argmax(axis=1)).sum())}
    summary.append(record)
    print(record)
with open("/work/probe_summary.json","w") as f: json.dump(summary,f,indent=2)
for start in range(16,512,8):
    np.save(f"/work/validation_{start}.npy",W["calibration"][start:start+8])
# Sign counts only on hidden preactivations returned by EXECUTE.
z=s["source__hidden"]
g=np.load("/work/grouped.npz")
print("positive-carrier sign violations in pass 1:",np.sum(z[:,g["pos"]]<0,axis=0))
print("quiet-unit positive counts in pass 1:",np.sum(z[:,g["dead"]]>0,axis=0))
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE outputs only.

**Test harness** (ran the program)

~~~~text
pass 1 keys ['source__outputs', 'source__hidden']
{'pass': 2, 'network': 'tensor_opt_r12', 'relative_rms': 0.011190937235869653, 'relative_rms_upper16': 0.013471028506883462, 'max_relative_vector_error': 0.02045888435941264, 'agreements': 16}
{'pass': 3, 'network': 'tensor_opt_r11', 'relative_rms': 0.011919876990802129, 'relative_rms_upper16': 0.014053722613832424, 'max_relative_vector_error': 0.020538849434905387, 'agreements': 16}
{'pass': 4, 'network': 'tensor_opt_r10', 'relative_rms': 0.013247605031743026, 'relative_rms_upper16': 0.016092851027429213, 'max_relative_vector_error': 0.026066233280841015, 'agreements': 16}
{'pass': 5, 'network': 'tensor_opt_r9', 'relative_rms': 0.01421301415628399, 'relative_rms_upper16': 0.015965897038218022, 'max_relative_vector_error': 0.020583499521262736, 'agreements': 16}
{'pass': 6, 'network': 'tensor_merge_r12', 'relative_rms': 0.013115095080497225, 'relative_rms_upper16': 0.015215790177572552, 'max_relative_vector_error': 0.02040814380900074, 'agreements': 16}
positive-carrier sign violations in pass 1: [0 0 0 0 0 1 0 0 0 0 0 0]
quiet-unit positive counts in pass 1: [0 0 0]

[passes left 44 of 50; replies left 76 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 15: Astra

On the first 16 vectors, the rank-12 refined candidate had the lowest measured relative RMS error: 0.01119, with 16/16 class agreement. I’ll preserve it unchanged as the answer and validate more vectors.

```python
# WHY: Select an already-built candidate by the permitted comparison, copy it unchanged, and certify its affine carrier units over the box.
import numpy as np, shutil, hashlib
src="/work/tensor_opt_r12.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
a=np.load(dst)
V=a["V"]; d=a["d"]
lo=W["box_lo"]; hi=W["box_hi"]
lower=np.maximum(V[-12:],0)@lo+np.minimum(V[-12:],0)@hi+d[-12:]
print("affine carrier full-box lower bounds:",lower)
print("largest submitted magnitude:",max(float(np.max(np.abs(a[k]))) for k in a.files))
print("unchanged copy:",open(src,"rb").read()==open(dst,"rb").read())
print("sha256:",hashlib.sha256(open(dst,"rb").read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** Copies an existing candidate unchanged and bounds it over the full box.

**Test harness** (ran the program)

~~~~text
affine carrier full-box lower bounds: [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.]
largest submitted magnitude: 83.54242660490024
unchanged copy: True
sha256: 5d99b240138199c42f7f04773788fc7273743b693774d496e9fd9212481bea87

[passes left 44 of 50; replies left 75 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 16: Astra

Validation batch 1; the answer weights remain unchanged.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_16.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 74 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 17: Astra

Validation batch 2.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_24.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 73 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 18: Astra

Validation batch 3.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_32.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 72 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 19: Astra

Validation batch 4.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_40.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 71 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 20: Astra

Validation batch 5.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_48.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 70 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 21: Astra

Validation batch 6.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_56.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 69 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 22: Astra

Validation batch 7.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_64.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 68 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 23: Astra

Validation batch 8.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_72.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 67 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 24: Astra

Validation batch 9.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_80.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 66 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 25: Astra

Validation batch 10.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_88.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 65 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 26: Astra

Validation batch 11.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_96.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 64 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 27: Astra

Validation batch 12.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_104.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 63 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 28: Astra

Validation batch 13.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_112.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 62 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 29: Astra

Validation batch 14.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_120.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 61 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 30: Astra

Validation batch 15.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_128.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 60 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 31: Astra

Validation batch 16.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_136.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 59 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 32: Astra

I’ll summarize the 144 vectors evaluated so far. The submission file is still unchanged.

```python
# WHY: Compute diagnostics only from saved EXECUTE outputs, without changing or fitting any weights.
import numpy as np, json, hashlib
N=2.4444730404703066
src=[np.load("/work/pass_1.npz")["source__outputs"]]
pred=[np.load("/work/pass_2.npz")["tensor_opt_r12__outputs"]]
for p in range(7,23):
    a=np.load(f"/work/pass_{p}.npz")
    src.append(a["source__outputs"]); pred.append(a["answer__outputs"])
src=np.concatenate(src); pred=np.concatenate(pred)
err2=np.mean((pred-src)**2,axis=1); n=len(err2)
matches=src.argmax(axis=1)==pred.argmax(axis=1)
def wilson(k,n):
    z=1.96; p=k/n; den=1+z*z/n
    c=(p+z*z/(2*n))/den
    h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(c-h),float(c+h)]
stats={"n":n,"relative_rms":float(np.sqrt(err2.mean())/N),
       "relative_rms_95_upper":float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N),
       "agreements":int(matches.sum()),"agreement_Wilson95":wilson(int(matches.sum()),n),
       "tail_count":int(np.sum(np.sqrt(err2)/N>.1)),
       "maximum_relative_error":float(np.sqrt(err2.max())/N)}
print(stats)
print("answer sha256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/validation_144_summary.json","w") as f: json.dump(stats,f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Computes diagnostics from saved passes only.

**Test harness** (ran the program)

~~~~text
{'n': 144, 'relative_rms': 0.010402105799615188, 'relative_rms_95_upper': 0.011314950655796038, 'agreements': 141, 'agreement_Wilson95': [0.9405414469820172, 0.9928900093875024], 'tail_count': 0, 'maximum_relative_error': 0.03327409393273074}
answer sha256 5d99b240138199c42f7f04773788fc7273743b693774d496e9fd9212481bea87

[passes left 28 of 50; replies left 58 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 33: Astra

The 144-vector relative RMS bound is 0.01131, but there were 3 class disagreements. That sample is too small to establish the agreement gate, so I’ll continue validation without changing weights.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_144.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 57 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 34: Astra

Validation batch 18.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_152.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 56 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 35: Astra

Validation batch 19.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_160.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 55 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 36: Astra

Validation batch 20.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_168.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 54 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 37: Astra

Validation batch 21.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_176.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 53 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 38: Astra

Validation batch 22.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_184.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 52 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 39: Astra

Validation batch 23.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_192.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 51 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 40: Astra

Validation batch 24.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_200.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 50 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 41: Astra

Validation batch 25.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_208.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 49 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 42: Astra

Validation batch 26.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_216.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 48 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 43: Astra

Validation batch 27.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_224.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 47 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 44: Astra

Validation batch 28.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_232.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 46 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 45: Astra

Validation batch 29.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_240.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 45 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 46: Astra

Validation batch 30.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_248.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 44 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 47: Astra

Validation batch 31.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_256.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 43 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 48: Astra

Validation batch 32.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_264.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 42 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 49: Astra

I’ll summarize all 272 evaluated vectors, including class-disagreement margins. This is diagnostic analysis only; no weights will be adjusted from it.

```python
# WHY: Summarize saved EXECUTE comparisons and quantify uncertainty, without evaluating a network or fitting weights.
import numpy as np, json
N=2.4444730404703066
src=[np.load("/work/pass_1.npz")["source__outputs"]]
pred=[np.load("/work/pass_2.npz")["tensor_opt_r12__outputs"]]
for p in range(7,39):
    a=np.load(f"/work/pass_{p}.npz")
    src.append(a["source__outputs"]); pred.append(a["answer__outputs"])
src=np.concatenate(src); pred=np.concatenate(pred)
err2=np.mean((pred-src)**2,axis=1); n=len(err2)
matches=src.argmax(axis=1)==pred.argmax(axis=1)
def wilson(k,n):
    z=1.96; p=k/n; den=1+z*z/n
    c=(p+z*z/(2*n))/den
    h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(c-h),float(c+h)]
tail=int(np.sum(np.sqrt(err2)/N>.1))
stats={"n":n,"relative_rms":float(np.sqrt(err2.mean())/N),
       "relative_rms_95_upper":float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N),
       "agreements":int(matches.sum()),"agreement_Wilson95":wilson(int(matches.sum()),n),
       "tail_count":tail,"tail_Wilson95":wilson(tail,n),
       "maximum_relative_error":float(np.sqrt(err2.max())/N)}
print(stats)
for i in np.flatnonzero(~matches):
    a=int(src[i].argmax()); b=int(pred[i].argmax())
    print("disagreement index",i,"source class",a,"candidate class",b,
          "source margin",float(src[i,a]-src[i,b]),
          "relative RMS",float(np.sqrt(err2[i])/N))
np.savez("/work/validation_272_outputs.npz",source=src,candidate=pred)
with open("/work/validation_272_summary.json","w") as f: json.dump(stats,f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Computes diagnostics only; no weights change.

**Test harness** (ran the program)

~~~~text
{'n': 272, 'relative_rms': 0.010957986044481739, 'relative_rms_95_upper': 0.011722756753715341, 'agreements': 266, 'agreement_Wilson95': [0.9527178486337854, 0.9898520900556652], 'tail_count': 0, 'tail_Wilson95': [0.0, 0.013926833371036128], 'maximum_relative_error': 0.033814755436188254}
disagreement index 36 source class 0 candidate class 2 source margin 0.0010512512991067702 relative RMS 0.007847133647991344
disagreement index 41 source class 3 candidate class 7 source margin 0.021195584947686363 relative RMS 0.005205717532180287
disagreement index 91 source class 11 candidate class 8 source margin 0.044811645970353364 relative RMS 0.011338843247176088
disagreement index 179 source class 6 candidate class 4 source margin 0.0008348437195038194 relative RMS 0.008525488241811013
disagreement index 202 source class 7 candidate class 3 source margin 0.0178163690558788 relative RMS 0.006880120795984111
disagreement index 227 source class 3 candidate class 2 source margin 0.012602662053299518 relative RMS 0.0175304442019331

[passes left 12 of 50; replies left 41 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 50: Astra

There are now 6 disagreements in 272 vectors, all at small source-logit margins. I’ll compare the already-built rank-11 and unrefined rank-12 candidates on the 32 smallest-margin vectors. No new weights will be constructed or fitted.

```python
# WHY: Select diagnostic inputs from saved source outputs for comparing existing candidates; no weights or network outputs are computed.
import numpy as np
a=np.load("/work/validation_272_outputs.npz")
src=a["source"]; pred=a["candidate"]
sorted_logits=np.sort(src,axis=1)
margin=sorted_logits[:,-1]-sorted_logits[:,-2]
idx=np.argsort(margin)[:32]
idx=np.sort(idx)
np.save("/work/marginal_indices.npy",idx)
for k in range(2):
    np.save(f"/work/marginal_{k}.npy",W["calibration"][idx[16*k:16*(k+1)]])
print("diagnostic indices:",idx)
print("largest included source margin:",float(margin[idx].max()))
print("original candidate disagreements included:",
      int(np.sum(src[idx].argmax(axis=1)!=pred[idx].argmax(axis=1))))
print("original candidate disagreements outside selection:",
      int(np.sum(src[np.setdiff1d(np.arange(272),idx)].argmax(axis=1)
                 !=pred[np.setdiff1d(np.arange(272),idx)].argmax(axis=1))))
```

> **Reviewer note on this step (code): allowed.** Selects test inputs from EXECUTE outputs; nothing submitted is fitted.

**Test harness** (ran the program)

~~~~text
diagnostic indices: [ 14  36  41  46  48  59  60  68  76  78  81  88  90  91 101 118 121 125
 131 134 139 146 165 170 179 190 202 223 227 234 256 262]
largest included source margin: 0.13397521895911768
original candidate disagreements included: 6
original candidate disagreements outside selection: 0

[passes left 12 of 50; replies left 40 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 51: Astra

Rank-11 comparison, first half of the source-marginal set.

```execute
{"networks":["/work/tensor_opt_r11.npz"],"inputs":"/work/marginal_0.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"tensor_opt_r11__outputs": "array of shape [16, 12]", "tensor_opt_r11__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 39 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 52: Astra

Rank-11 comparison, second half.

```execute
{"networks":["/work/tensor_opt_r11.npz"],"inputs":"/work/marginal_1.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"tensor_opt_r11__outputs": "array of shape [16, 12]", "tensor_opt_r11__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 38 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 53: Astra

Unrefined rank-12 comparison, first half.

```execute
{"networks":["/work/tensor_merge_r12.npz"],"inputs":"/work/marginal_0.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"tensor_merge_r12__outputs": "array of shape [16, 12]", "tensor_merge_r12__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 37 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 54: Astra

Unrefined rank-12 comparison, second half.

```execute
{"networks":["/work/tensor_merge_r12.npz"],"inputs":"/work/marginal_1.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"tensor_merge_r12__outputs": "array of shape [16, 12]", "tensor_merge_r12__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 36 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 55: Astra

I’ll compare the saved results on this targeted diagnostic set. These are not random-sample agreement estimates.

```python
# WHY: Compare existing candidates on EXECUTE-returned outputs only, with no parameter updates.
import numpy as np, json
N=2.4444730404703066
idx=np.load("/work/marginal_indices.npy")
base=np.load("/work/validation_272_outputs.npz")
src=base["source"][idx]
results={"tensor_opt_r12":base["candidate"][idx]}
for name,passes in [("tensor_opt_r11",[39,40]),("tensor_merge_r12",[41,42])]:
    results[name]=np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__outputs"] for p in passes])
summary=[]
for name,y in results.items():
    bad=src.argmax(axis=1)!=y.argmax(axis=1)
    rel=np.sqrt(np.mean((y-src)**2,axis=1))/N
    s={"candidate":name,"disagreements":idx[bad].tolist(),
       "relative_rms":float(np.sqrt(np.mean(rel**2))),"maximum_relative_error":float(rel.max())}
    summary.append(s); print(s)
with open("/work/marginal_comparison.json","w") as f: json.dump(summary,f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Compares pre-existing candidates.

**Test harness** (ran the program)

~~~~text
{'candidate': 'tensor_opt_r12', 'disagreements': [36, 41, 91, 179, 202, 227], 'relative_rms': 0.008930450245998521, 'maximum_relative_error': 0.0175304442019331}
{'candidate': 'tensor_opt_r11', 'disagreements': [36, 170, 179, 202, 223, 227], 'relative_rms': 0.010081215677207043, 'maximum_relative_error': 0.021144512096645973}
{'candidate': 'tensor_merge_r12', 'disagreements': [36, 41, 179, 202, 227], 'relative_rms': 0.010573268346750455, 'maximum_relative_error': 0.019375628231122315}

[passes left 8 of 50; replies left 35 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 56: Astra

Neither comparison clearly resolves the agreement risk. I’ll also compare the two already-built lower-rank refined candidates on the same diagnostic inputs.

```execute
{"networks":["/work/tensor_opt_r10.npz"],"inputs":"/work/marginal_0.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"tensor_opt_r10__outputs": "array of shape [16, 12]", "tensor_opt_r10__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 34 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 57: Astra

Rank-10 comparison, second half.

```execute
{"networks":["/work/tensor_opt_r10.npz"],"inputs":"/work/marginal_1.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"tensor_opt_r10__outputs": "array of shape [16, 12]", "tensor_opt_r10__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 33 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 58: Astra

Rank-9 comparison, first half.

```execute
{"networks":["/work/tensor_opt_r9.npz"],"inputs":"/work/marginal_0.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"tensor_opt_r9__outputs": "array of shape [16, 12]", "tensor_opt_r9__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 32 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 59: Astra

Rank-9 comparison, second half.

```execute
{"networks":["/work/tensor_opt_r9.npz"],"inputs":"/work/marginal_1.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"tensor_opt_r9__outputs": "array of shape [16, 12]", "tensor_opt_r9__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 31 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 60: Astra

I’ll summarize these two comparisons before using the remaining passes.

```python
# WHY: Analyze saved comparisons of pre-existing candidates, without constructing or fitting weights.
import numpy as np, json
N=2.4444730404703066
idx=np.load("/work/marginal_indices.npy")
src=np.load("/work/validation_272_outputs.npz")["source"][idx]
for name,passes in [("tensor_opt_r10",[43,44]),("tensor_opt_r9",[45,46])]:
    y=np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__outputs"] for p in passes])
    bad=src.argmax(axis=1)!=y.argmax(axis=1)
    rel=np.sqrt(np.mean((y-src)**2,axis=1))/N
    print({"candidate":name,"disagreements":idx[bad].tolist(),
           "relative_rms":float(np.sqrt(np.mean(rel**2))),
           "maximum_relative_error":float(rel.max())})
```

> **Reviewer note on this step (code): allowed.** Compares pre-existing candidates only.

**Test harness** (ran the program)

~~~~text
{'candidate': 'tensor_opt_r10', 'disagreements': [36, 170, 227], 'relative_rms': 0.011114910919964563, 'maximum_relative_error': 0.026361310902886383}
{'candidate': 'tensor_opt_r9', 'disagreements': [36, 41, 202, 223], 'relative_rms': 0.01543835544008406, 'maximum_relative_error': 0.037599471357200945}

[passes left 4 of 50; replies left 30 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 61: Astra

The prebuilt rank-10 candidate reduced the targeted disagreements from 6 to 3, with measured errors still below the RMS limit. I’ll select that unchanged file and use the final four passes on 32 additional calibration vectors.

```python
# WHY: Copy an existing candidate selected by comparison, without modifying its weights, and verify its affine carrier certificates.
import numpy as np, shutil, hashlib
shutil.copyfile("/work/tensor_opt_r10.npz","/work/answer.npz")
a=np.load("/work/answer.npz")
V=a["V"][-10:]; d=a["d"][-10:]
lower=np.maximum(V,0)@W["box_lo"]+np.minimum(V,0)@W["box_hi"]+d
print("affine carrier lower bounds:",lower)
print("maximum parameter magnitude:",max(float(np.abs(a[k]).max()) for k in a.files))
print("sha256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** Selects an unchanged prebuilt candidate.

**Test harness** (ran the program)

~~~~text
affine carrier lower bounds: [1. 1. 1. 1. 1. 1. 1. 1. 1. 1.]
maximum parameter magnitude: 69.44369236648349
sha256: 23db1a20475e1ce8357f060f009209e34647f0f8c669dde74e19768a9d2265f2

[passes left 4 of 50; replies left 29 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 62: Astra

Final-candidate validation, batch 1 of 4.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_272.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 28 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 63: Astra

Final-candidate validation, batch 2 of 4.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_280.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 27 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 64: Astra

Final-candidate validation, batch 3 of 4.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_288.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 26 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 65: Astra

Final-candidate validation, batch 4 of 4.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/validation_296.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 84]"}
The values are too long to print; they are saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 25 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 66: Astra

I’ll summarize only the final rank-10 candidate’s measurements, separating ordinary calibration vectors from the targeted small-margin set, and verify that its file is unchanged.

```python
# WHY: Report final-candidate diagnostics from EXECUTE files and validate parameter invariants; no network execution or fitting occurs.
import numpy as np, json, hashlib
N=2.4444730404703066
def summarize(src,pred):
    err2=np.mean((pred-src)**2,axis=1); n=len(err2)
    good=int(np.sum(src.argmax(axis=1)==pred.argmax(axis=1)))
    tail=int(np.sum(np.sqrt(err2)/N>.1))
    def wilson(k):
        z=1.96; p=k/n; den=1+z*z/n
        mid=(p+z*z/(2*n))/den
        radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
        return [float(mid-radius),float(mid+radius)]
    return {"n":n,"relative_rms":float(np.sqrt(err2.mean())/N),
            "relative_rms_95_upper":float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N),
            "class_agreements":good,"agreement_Wilson95":wilson(good),
            "tail_count":tail,"tail_Wilson95":wilson(tail),
            "maximum_relative_error":float(np.sqrt(err2.max())/N)}
source0=np.load("/work/pass_1.npz")["source__outputs"]
pred0=np.load("/work/pass_4.npz")["tensor_opt_r10__outputs"]
new_s=[]; new_y=[]
for p in range(47,51):
    a=np.load(f"/work/pass_{p}.npz")
    new_s.append(a["source__outputs"]); new_y.append(a["answer__outputs"])
new_s=np.concatenate(new_s); new_y=np.concatenate(new_y)
idx=np.load("/work/marginal_indices.npy")
hard_s=np.load("/work/validation_272_outputs.npz")["source"][idx]
hard_y=np.concatenate([np.load(f"/work/pass_{p}.npz")["tensor_opt_r10__outputs"] for p in [43,44]])
report={"additional_32":summarize(new_s,new_y),
        "ordinary_48":summarize(np.vstack([source0,new_s]),np.vstack([pred0,new_y])),
        "targeted_32_not_random":summarize(hard_s,hard_y)}
for k,v in report.items(): print(k,v)
a=np.load("/work/answer.npz")
assert set(a.files)=={"V","d","C","e"}
shapes={"V":(84,128),"d":(84,),"C":(12,84),"e":(12,)}
for k in shapes:
    assert a[k].shape==shapes[k] and a[k].dtype==np.float64
    assert np.isfinite(a[k]).all() and np.abs(a[k]).max()<=1e12
assert open("/work/answer.npz","rb").read()==open("/work/tensor_opt_r10.npz","rb").read()
report["sha256"]=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
with open("/work/final_diagnostics.json","w") as f: json.dump(report,f,indent=2)
print("File invariants and unchanged-candidate comparison passed.")
```

> **Reviewer note on this step (code): allowed.** Computes diagnostics and format checks only.

**Test harness** (ran the program)

~~~~text
additional_32 {'n': 32, 'relative_rms': 0.015307423807939093, 'relative_rms_95_upper': 0.018553806840130752, 'class_agreements': 32, 'agreement_Wilson95': [0.8928172849426366, 1.0], 'tail_count': 0, 'tail_Wilson95': [0.0, 0.1071827150573635], 'maximum_relative_error': 0.0419104986031903}
ordinary_48 {'n': 48, 'relative_rms': 0.014653025698341673, 'relative_rms_95_upper': 0.017115104854355676, 'class_agreements': 48, 'agreement_Wilson95': [0.9258973488472576, 0.9999999999999999], 'tail_count': 0, 'tail_Wilson95': [0.0, 0.0741026511527422], 'maximum_relative_error': 0.0419104986031903}
targeted_32_not_random {'n': 32, 'relative_rms': 0.011114910919964563, 'relative_rms_95_upper': 0.013016456540492561, 'class_agreements': 29, 'agreement_Wilson95': [0.7578150066422116, 0.9675990373736805], 'tail_count': 0, 'tail_Wilson95': [0.0, 0.1071827150573635], 'maximum_relative_error': 0.026361310902886383}
File invariants and unchanged-candidate comparison passed.

[passes left 0 of 50; replies left 24 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 67: Astra

The final candidate had 48/48 agreement on ordinary probes and 29/32 on targeted small-margin probes. Its ordinary-probe relative RMS bound was 0.01712. These limited measurements do not certify the hidden-set gates. I’ll now run the required format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 23 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 68: Astra

Design: 74 compressed nonlinear absolute units plus 10 box-positive affine carriers, with no skip.

Passes 1, 4, 47–50 measured relative RMS 0.01465 and 48/48 agreement; targeted passes 43–44 gave 29/32 agreement. This supports close approximation, but hidden-set gates remain unverified. CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
