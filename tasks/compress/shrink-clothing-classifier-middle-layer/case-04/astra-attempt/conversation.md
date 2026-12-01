# Conversation: Shrink a clothing classifier's middle layer, case 04

| | |
|---|---|
| Task | [Shrink a clothing classifier's middle layer](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 58 |
| Test runs used | 50 of 50 |
| Thinking time | 27 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solver computed weighted low-rank approximations of W2 using only the weights: an incoming metric built from W1 Gram matrices (with Gaussian spatial smoothing over the 28x28 grid of W1 filters) passed through an arc-cosine ReLU kernel, and an outgoing metric built from the centered W3 Gram matrix scaled by an arcsine factor. A two-sided weighted SVD truncated to rank 6 gave A and B, and the bias was corrected as b2 + (W2 - AB) m, where m is the expected ReLU-mean direction derived from W1 norms. Twelve variants were built, compared against the source on practice inputs via EXECUTE, and the best agreeing variant (p02_angular_local) was copied unchanged as the answer.

**Rule check (followed the rules):** All code worked on weights or on saved EXECUTE results; the candidates were built from weight-only objectives before any pass was run. Selection among the fixed candidates used EXECUTE results, which is allowed.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and build replacements using weight-only objectives. I’ll use EXECUTE only to compare candidates already constructed, not to fit their parameters.

```python
# WHY: Inspect the supplied weights and their spectra without evaluating any input.
import numpy as np
from pathlib import Path

print(type(W))
for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
    v = np.asarray(W[k])
    print(k, v.shape, v.dtype, "range", (v.min(), v.max()),
          "norm", np.linalg.norm(v))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k], dtype=np.float64)
                                      for k in ("W1","b1","W2","b2","W3","b3")})
for k in ("W1", "W2", "W3"):
    s = np.linalg.svd(W[k], compute_uv=False)
    print(k, "singular values:", np.round(s[:40], 5))
    print(k, "energy fractions:", [(r, float(np.sum(s[:r]**2)/np.sum(s**2)))
                                   for r in (3,6,9,12) if r <= len(s)])
print("b1", np.round(W["b1"], 4))
print("b2", np.round(W["b2"], 4))
print("b3", np.round(W["b3"], 4))
```

> **Reviewer note on this step (code): allowed.** Weight statistics and spectra only.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
W1 (128, 784) float64 range (np.float64(-0.5464310050010681), np.float64(0.4408581852912903)) norm 17.636835363281737
b1 (128,) float64 range (np.float64(-0.07140105217695236), np.float64(0.09999576210975647)) norm 0.3238541196024789
W2 (128, 128) float64 range (np.float64(-0.37686365842819214), np.float64(0.3306361734867096)) norm 10.192003951765304
b2 (128,) float64 range (np.float64(-0.13487695157527924), np.float64(0.15595749020576477)) norm 0.7070906947937982
W3 (10, 128) float64 range (np.float64(-0.432544469833374), np.float64(0.25091126561164856)) norm 3.7555778180285055
b3 (10,) float64 range (np.float64(-0.08384077996015549), np.float64(0.11081083118915558)) norm 0.1801530501113891
W1 singular values: [4.904   4.5959  4.44028 4.16567 3.98235 3.65164 3.55208 3.30322 3.20232
 3.06246 2.91632 2.76457 2.62489 2.57389 2.48154 2.42382 2.242   2.2268
 2.11818 2.00689 1.95899 1.8993  1.86958 1.78417 1.74826 1.70141 1.65781
 1.6259  1.54858 1.49112 1.45414 1.37267 1.35232 1.32468 1.30046 1.28813
 1.27769 1.22946 1.19693 1.1803 ]
W1 energy fractions: [(3, 0.2086031636704719), (6, 0.3582423772796327), (9, 0.4668503368932728), (12, 0.5489134825964392)]
W2 singular values: [3.07501 2.8324  2.65552 2.28143 2.23295 2.20115 2.00917 1.83931 1.68987
 1.62527 1.55488 1.49396 1.38406 1.37217 1.29735 1.24971 1.20085 1.16973
 1.15557 1.14635 1.09594 1.07768 1.0575  1.05047 1.01684 1.00275 0.98373
 0.96717 0.94611 0.92832 0.91383 0.89841 0.89023 0.86898 0.85812 0.85369
 0.83181 0.8092  0.807   0.79659]
W2 energy fractions: [(3, 0.23614417496889398), (6, 0.3808929849239003), (9, 0.4798126736909836), (12, 0.5500021681853291)]
W3 singular values: [1.86847 1.49922 1.27173 1.23101 1.14368 0.99768 0.97632 0.868   0.83761
 0.72197]
W3 energy fractions: [(3, 0.5215513148465202), (6, 0.7923019040925595), (9, 0.9630441940515724)]
b1 [ 0.0088 -0.0593  0.0163  0.0622 -0.0195  0.0009 -0.0453 -0.0314  0.0178
  0.0573 -0.0126  0.0112  0.0008 -0.0237 -0.0204  0.0389  0.0008 -0.0433
  0.1     0.014  -0.0485 -0.0036 -0.0004  0.0074 -0.0382 -0.0339  0.0184
 -0.0309 -0.0509  0.0351  0.0158 -0.0115 -0.016  -0.0178 -0.0281 -0.025
 -0.0091 -0.0538 -0.0381 -0.0261 -0.0203 -0.0124  0.0104 -0.0449  0.0105
  0.0045 -0.0291  0.0394 -0.0091 -0.0377 -0.0306  0.0009 -0.0203 -0.0038
 -0.0287 -0.008  -0.0156 -0.0231  0.0069 -0.0317 -0.0311  0.0311 -0.0332
  0.0129  0.0397 -0.0189 -0.0288  0.0045 -0.0206 -0.0085 -0.0187 -0.023
 -0.0212  0.033   0.0223 -0.0134  0.0164 -0.0013  0.0003 -0.0141 -0.0714
 -0.049   0.0039 -0.0277  0.0056  0.0197  0.0244 -0.0132  0.0061  0.0064
 -0.0225  0.0115 -0.0029 -0.0135  0.0196 -0.034   0.0021 -0.0477  0.0219
  0.0044  0.0054 -0.0184 -0.0446 -0.0284 -0.0381 -0.0075  0.0598 -0.0125
 -0.0432  0.0135  0.0093 -0.0056 -0.0083 -0.0173 -0.0375 -0.0081 -0.019
  0.0009  0.0229 -0.0082 -0.0261  0.0027 -0.0515 -0.0075 -0.0431  0.0079
 -0.0315 -0.0495]
b2 [ 0.0648  0.0758 -0.0177 -0.0045 -0.0196  0.0156  0.0293 -0.0078  0.0617
  0.087   0.0336  0.1037 -0.06
... [1096 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll examine how W2’s dominant directions align with the fixed neighboring layers. This will help define a path-weighted rank-six approximation using only the weights.

```python
# WHY: Examine weight geometry and path products to design a low-rank objective.
import numpy as np
from scipy.linalg import eigh
w = np.load("/work/source_weights.npz")
W1, W2, W3 = [w[k] for k in ("W1","W2","W3")]
C3 = W3 - W3.mean(axis=0, keepdims=True)
u,s,vt = np.linalg.svd(W2, full_matrices=False)
print("W2 singular vectors: outgoing and incoming path strengths")
for i in range(16):
    print(i, round(s[i],3), round(np.linalg.norm(C3 @ u[:,i]),3),
          round(np.linalg.norm(vt[i] @ W1),3))
for name, m in [("W3 W2", C3@W2),
                ("W2 W1", W2@W1),
                ("W3 W2 W1", C3@W2@W1)]:
    sv = np.linalg.svd(m, compute_uv=False)
    print(name, "singular values", np.round(sv[:16],4))
    print("rank6 energy", (sv[:6]**2).sum()/(sv**2).sum())
r1=np.linalg.norm(W1, axis=1)
r2=np.linalg.norm(W2, axis=1)
r3=np.linalg.norm(C3, axis=0)
print("Row norms W1", np.round(np.quantile(r1,[0,.1,.25,.5,.75,.9,1]),4))
print("Row sums W1", np.round(np.quantile(W1.sum(axis=1),[0,.1,.25,.5,.75,.9,1]),4))
print("Row sums W2", np.round(np.quantile(W2.sum(axis=1),[0,.1,.25,.5,.75,.9,1]),4))
print("W1 positive fraction", np.mean(W1>0))
print("W2 positive fraction", np.mean(W2>0))
print("Centered W3 row inner products\n", np.round(C3@C3.T,3))
print("Norm b2 divided by W2 row norms",np.linalg.norm(w["b2"]/r2))
# Spatial roughness of first-layer weight images, not input images.
f=W1.reshape(128,28,28)
print("W1 spatial correlation: horizontal, vertical",
      np.sum(f[:,:,:-1]*f[:,:,1:])/np.sum(f[:,:,:-1]**2),
      np.sum(f[:,:-1,:]*f[:,1:,:])/np.sum(f[:,:-1,:]**2))
```

> **Reviewer note on this step (code): allowed.** Weight products, norms and singular vectors only; no input is evaluated.

**Test harness** (ran the program)

~~~~text
W2 singular vectors: outgoing and incoming path strengths
0 3.075 1.042 3.361
1 2.832 1.32 3.209
2 2.656 0.933 3.76
3 2.281 0.972 3.224
4 2.233 0.857 3.433
5 2.201 1.016 2.741
6 2.009 0.7 3.096
7 1.839 0.625 3.105
8 1.69 0.457 2.567
9 1.625 0.595 2.67
10 1.555 0.412 2.362
11 1.494 0.314 2.4
12 1.384 0.162 2.204
13 1.372 0.348 2.08
14 1.297 0.223 1.844
15 1.25 0.355 1.733
W3 W2 singular values [4.3426 3.0639 2.6784 2.3996 1.7559 1.7281 1.3908 1.2106 0.9141 0.    ]
rank6 energy 0.9177311063924318
W2 W1 singular values [11.3043 10.4263  8.8623  8.1544  7.3126  6.6585  5.8487  5.3341  4.5974
  4.1445  3.7872  3.246   2.9701  2.6021  2.4844  2.3884]
rank6 energy 0.698002355905914
W3 W2 W1 singular values [13.1624  9.9259  8.5858  6.9656  5.7598  5.3301  3.6462  2.8748  2.2921
  0.    ]
rank6 energy 0.9444194425040715
Row norms W1 [1.1905 1.2935 1.3621 1.5133 1.6858 1.8365 2.1397]
Row sums W1 [-9.3446 -5.0983 -3.2275 -1.6766  0.4005  1.6791  9.6799]
Row sums W2 [-4.9272e+00 -2.1685e+00 -6.1860e-01  1.6000e-03  6.2630e-01  1.4609e+00
  2.3485e+00]
W1 positive fraction 0.4939512914540816
W2 positive fraction 0.5008544921875
Centered W3 row inner products
 [[ 1.012 -0.234  0.024 -0.119 -0.013 -0.031  0.204 -0.505 -0.147 -0.192]
 [-0.234  1.15  -0.159  0.116 -0.059 -0.267 -0.03  -0.319 -0.114 -0.084]
 [ 0.024 -0.159  0.924 -0.024  0.212 -0.339  0.133 -0.372 -0.088 -0.312]
 [-0.119  0.116 -0.024  1.182 -0.007 -0.293 -0.007 -0.384 -0.095 -0.369]
 [-0.013 -0.059  0.212 -0.007  0.989 -0.459  0.074 -0.211 -0.23  -0.297]
 [-0.031 -0.267 -0.339 -0.293 -0.459  1.575 -0.411  0.332 -0.232  0.123]
 [ 0.204 -0.03   0.133 -0.007  0.074 -0.411  0.897 -0.447 -0.187 -0.225]
 [-0.505 -0.319 -0.372 -0.384 -0.211  0.332 -0.447  1.504 -0.063  0.465]
 [-0.147 -0.114 -0.088 -0.095 -0.23  -0.232 -0.187 -0.063  1.491 -0.336]
 [-0.192 -0.084 -0.312 -0.369 -0.297  0.123 -0.225  0.465 -0.336  1.227]]
Norm b2 divided by W2 row norms 0.7908135438085682
W1 spatial correlation: horizontal, vertical 0.5061395003867912 0.6087828338725201

[passes left 50 of 50; replies left 88 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 3: Astra

I’ll use weighted reconstruction of W2 as the main objective. The metrics will reflect neighboring-layer strengths, angles between weight rows, and spatial smoothness of W1’s filters. I’ll also construct norm-preserving variants, with bias corrections derived solely from weight norms.

```python
# WHY: Build and inspect weight-only metrics; no inputs or network activations are computed.
import numpy as np
from scipy.linalg import eigh
from pathlib import Path

w=np.load("/work/source_weights.npz")
W1,W2,W3=[w[k] for k in ("W1","W2","W3")]
V=W3-W3.mean(axis=0,keepdims=True)
yy,xx=np.mgrid[:28,:28]
coords=np.stack((yy.ravel(),xx.ravel()),axis=1)
d2=((coords[:,None,:]-coords[None,:,:])**2).sum(axis=2)
K0=np.eye(784)
Ks={str(s): np.exp(-d2/(2*s*s)) for s in (1.,1.5,3.,6.)}
Ks["0"]=K0
Ks["mix"]=.1*K0+.25*Ks["1.0"]+.4*Ks["3.0"]+.25*Ks["6.0"]

def angular_metric(H):
    r=np.sqrt(np.maximum(np.diag(H),1e-14))
    R=np.clip(H/np.outer(r,r),-1,1)
    # Centered angular kernel of weight-row directions.
    C=np.outer(r,r)*(np.sqrt(np.maximum(0,1-R*R))+
                    (np.pi-np.arccos(R))*R-1)/(2*np.pi)
    C=(C+C.T)/2
    C+=np.eye(len(r))*np.trace(C)/len(r)*1e-6
    return C,r/np.sqrt(2*np.pi)

metrics={}
for name in ("0","1.5","3.0","mix"):
    H=W1@Ks[name]@W1.T
    C,m=angular_metric(H)
    Q0=W2@C@W2.T
    rr=np.sqrt(np.maximum(np.diag(Q0),1e-14))
    R=np.clip(Q0/np.outer(rr,rr),-1,1)
    G=(V.T@V)*(.25+np.arcsin(R)/(2*np.pi))
    G=(G+G.T)/2
    G+=np.eye(128)*np.trace(G)/128*1e-5
    metrics["C_"+name]=C
    metrics["m_"+name]=m
    metrics["G_"+name]=G
    ev=np.linalg.eigvalsh(C)[::-1]
    print(name, "norm-direction range",np.round(np.quantile(m,[0,.5,1]),3),
          "metric top6 fraction",round(ev[:6].sum()/ev.sum(),4),
          "G eig range",np.round([np.linalg.eigvalsh(G)[0],
                                  np.linalg.eigvalsh(G)[-1]],6))
np.savez("/work/weight_metrics.npz",**metrics)
```

> **Reviewer note on this step (code): allowed.** Analytic kernel metrics built from weight Gram matrices and spatial kernels, with no concrete input.

**Test harness** (ran the program)

~~~~text
0 norm-direction range [0.475 0.604 0.854] metric top6 fraction 0.2821 G eig range [0.002966 0.818849]
1.5 norm-direction range [0.914 1.297 2.271] metric top6 fraction 0.372 G eig range [0.002745 0.821134]
3.0 norm-direction range [0.956 1.617 3.202] metric top6 fraction 0.4785 G eig range [0.002619 0.823836]
mix norm-direction range [0.852 1.404 3.021] metric top6 fraction 0.522 G eig range [0.002571 0.825157]

[passes left 50 of 50; replies left 87 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 4: Astra

I’ll freeze a 12-candidate portfolio before testing. Besides weighted SVD, it will include variants that reconstruct row norms or linear and quadratic weight tensors. Every optimization target is derived from the weights; none uses examples, logits, or EXECUTE results.

```python
# WHY: Construct a fixed portfolio by low-rank reconstruction of weight matrices and tensors.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
from pathlib import Path
code = r'''
import numpy as np
from scipy.optimize import minimize
import json, time

w=np.load("/work/source_weights.npz")
metrics=np.load("/work/weight_metrics.npz")
W1,W2,W3,b2=[w[k] for k in ("W1","W2","W3","b2")]
V=W3-W3.mean(axis=0,keepdims=True)
Q=V.T@V
q=np.diag(Q)
n=128; rank=6
manifest=[]

def root(C):
    e,u=np.linalg.eigh((C+C.T)/2)
    e=np.maximum(e,np.max(e)*1e-9)
    return (u*np.sqrt(e))@u.T,(u/np.sqrt(e))@u.T

def weighted(C,G):
    L,Li=root(C); R,Ri=root(G)
    U,s,T=np.linalg.svd(R@W2@L,full_matrices=False)
    A=Ri@ (U[:,:rank]*np.sqrt(s[:rank]))
    D=np.sqrt(s[:rank])[:,None]*T[:rank]
    return A,D@Li,L,Li

def balanced(Y):
    U,s,T=np.linalg.svd(Y,full_matrices=False)
    return U[:,:rank]*np.sqrt(s[:rank]),np.sqrt(s[:rank])[:,None]*T[:rank]

def save(name,A,B,b,desc,extra=None):
    path="/work/"+name+".npz"
    np.savez(path,A=np.asarray(A,dtype=np.float64),
             B=np.asarray(B,dtype=np.float64),b2p=np.asarray(b,dtype=np.float64))
    row={"name":name,"path":path,"design":desc}
    if extra: row.update(extra)
    manifest.append(row)
    M=A@B
    print(name,"||W2-M||",round(np.linalg.norm(W2-M),4),
          "||bias||",round(np.linalg.norm(b),4),
          "||centered W3 error||",round(np.linalg.norm(V@(W2-M)),4),flush=True)

H=W1@W1.T
C=(H+np.diag(np.diag(H)))/4
G=(Q+np.diag(q))/4
A,B,_,_=weighted(C,G)
save("p00_path",A,B,b2,"Two-sided path-weighted SVD; original bias.")

for num,key,label in [(1,"0","white"),(2,"1.5","local"),
                      (3,"3.0","smooth"),(4,"mix","multiscale")]:
    C=metrics["C_"+key]; G=metrics["G_"+key]; m=metrics["m_"+key]
    A,B,_,_=weighted(C,G)
    save(f"p{num:02d}_angular_{label}",A,B,b2+(W2-A@B)@m,
         "Angular weight metrics, weighted SVD, weight-norm anchor correction: "+key)

C=metrics["C_mix"]; m=metrics["m_mix"]
G=Q+.2*np.diag(q)
A,B,_,_=weighted(C,G)
save("p05_linear_multiscale",A,B,b2+(W2-A@B)@m,
     "Multiscale incoming metric; linear outgoing paths plus 0.2 diagonal ridge.")

C=metrics["C_3.0"]; m=metrics["m_3.0"]
C=C+np.outer(m,m)
H=W2@C@W2.T
r=np.sqrt(np.diag(H)); R=np.clip(H/np.outer(r,r),-1,1)
G=Q*(.25+np.arcsin(R)/(2*np.pi))
G+=np.eye(n)*np.trace(G)/n*1e-5
A,B,_,_=weighted(C,G)
save("p06_uncentered_smooth",A,B,b2,
     "Smooth incoming metric with protected norm direction; original bias.")

def optimize_norm(key,lam,name):
    C=metrics["C_"+key]; G=metrics["G_"+key]; m=metrics["m_"+key]
    A,B,L,Li=weighted(C,G)
    X=W2@L
    rn=np.linalg.norm(X,axis=1)
    A,D=balanced(A@B@L)
    dg=np.diag(G)
    def fun(z):
        a=z[:n*rank].reshape(n,rank)
        d=z[n*rank:].reshape(rank,n)
        Y=a@d; E=Y-X
        s=np.sqrt(np.sum(Y*Y,axis=1)+1e-20)
        dr=s-rn
        GE=G@E
        loss=np.sum(E*GE)+lam*np.sum(dg*dr*dr)
        grad=2*GE+2*lam*(dg*dr/s)[:,None]*Y
        return loss,np.r_[(grad@d.T).ravel(),(a.T@grad).ravel()]
    z0=np.r_[A.ravel(),D.ravel()]
    start=fun(z0)[0]
    res=minimize(fun,z0,jac=True,method="L-BFGS-B",
                 options={"maxiter":650,"ftol":1e-12,"gtol":1e-6,"maxls":40})
    A=res.x[:n*rank].reshape(n,rank); B=res.x[n*rank:].reshape(rank,n)@Li
    print(name,"weight objective",start,"->",res.fun,"iterations",res.nit,flush=True)
    save(name,A,B,b2+(W2-A@B)@m,
         f"Weighted matrix reconstruction plus row-norm penalty {lam}; metric {key}.",
         {"objective_initial":float(start),"objective_final":float(res.fun)})

optimize_norm("3.0",1.0,"p07_norm_smooth")
optimize_norm("mix",2.0,"p08_norm_multiscale")

def optimize_tensor(key,name,affine=False):
    C=metrics["C_"+key]; G=metrics["G_"+key]; m=metrics["m_"+key]
    A,B,L,Li=weighted(C,G)
    X=W2@L
    c0=W2@m+b2
    if affine: X=np.column_stack((X,c0))
    A,D=balanced(A@B@L)
    nr=np.linalg.norm(X,axis=1)
    target0=V@nr
    target1=V@X
    target2=np.stack([X.T@((v/nr)[:,None]*X) for v in V])
    ridge=.1 if affine else .05
    coef0=1/(2*np.pi); coef2=1/(4*np.pi)
    def fun(z):
        a=z[:n*rank].reshape(n,rank)
        d=z[n*rank:2*n*rank].reshape(rank,n)
        Y=a@d
        if affine: Y=np.column_stack((Y,z[2*n*rank:]))
        E=Y-X
        s=np.sqrt(np.sum(Y*Y,axis=1)+1e-20)
        e0=V@s-target0
        e1=V@Y-target1
        loss=.25*np.sum(e1*e1)+.25*ridge*np.sum(q[:,None]*E*E)+coef0*(e0@e0)
        grad=.5*(V.T@e1)+.5*ridge*q[:,None]*E
        grad+=2*coef0*((V.T@e0)/s)[:,None]*Y
        loss2=0.
        grad2=np.zeros_like(Y)
        for k,v in enumerate(V):
            e2=Y.T@((v/s)[:,None]*Y)-target2[k]
            loss2+=np.sum(e2*e2)
            YD=Y@e2
            grad2+=(4*v/s)[:,None]*YD
            grad2-=(2*v/(s**3)*np.sum(YD*Y,axis=1))[:,None]*Y
        loss+=coef2*loss2
        grad+=coef2*grad2
        g=np.r_[(grad[:,:n]@d.T).ravel(),(a.T@grad[:,:n]).ravel()]
        if affine: g=np.r_[g,grad[:,-1]]
        return loss,g
    z0=np.r_[A.ravel(),D.ravel()]
    if affine: z0=np.r_[z0,c0]
    loss0,g=fun(z0)
    # Finite differences validate only this explicit weight-tensor objective.
    errs=[]
    for j in (0,139,767,1041,len(z0)-1):
        zp=z0.copy(); zm=z0.copy()
        eps=1e-5
        zp[j]+=eps; zm[j]-=eps
        fd=(fun(zp)[0]-fun(zm)[0])/(2*eps)
        errs.append(abs(fd-g[j])/max(1.,abs(fd),abs(g[j])))
    print(name,"gradient check",max(errs),flush=True)
    res=minimize(fun,z0,jac=True,method="L-BFGS-B",
                 options={"maxiter":850,"ftol":1e-11,"gtol":2e-6,"maxls":40})
    A=res.x[:n*rank].reshape(n,rank)
    B=res.x[n*rank:2*n*rank].reshape(rank,n)@Li
    b=(res.x[2*n*rank:]-A@B@m) if affine else b2+(W2-A@B)@m
    print(name,"weight tensor objective",loss0,"->",res.fun,
          "iterations",res.nit,flush=True)
    save(name,A,B,b,
         f"Linear, row-norm and quadratic weight-tensor reconstruction; metric {key}; affine={affine}.",
         {"objective_initial":float(loss0),"objective_final":float(res.fun),
          "gradient_check":float(max(errs))})

optimize_tensor("3.0","p09_tensor_smooth")
optimize_tensor("mix","p10_tensor_multiscale")
optimize_tensor("mix","p11_tensor_affine",True)
with open("/work/portfolio.json","w") as f: json.dump(manifest,f,indent=2)
# Commit evaluation indices independently of any behavior.
rng=np.random.default_rng(48621)
indices=rng.permutation(200).tolist()
with open("/work/evaluation_plan.json","w") as f:
    json.dump({"initial":indices[:24],"additional":indices[24:144],
               "remaining":indices[144:]},f,indent=2)
print("INITIAL INDICES",indices[:24],flush=True)
print("Portfolio fixed:",len(manifest),flush=True)
'''
Path("/work/build_portfolio.py").write_text(code)
exec(compile(code,"/work/build_portfolio.py","exec"))
```

> **Reviewer note on this step (code): allowed.** All targets are weight tensors (W2@L, V@X); none use outputs, labels or EXECUTE results.

**Test harness** (ran the program)

~~~~text
p00_path ||W2-M|| 8.2666 ||bias|| 0.7071 ||centered W3 error|| 2.1164
p01_angular_white ||W2-M|| 8.2788 ||bias|| 8.7712 ||centered W3 error|| 2.1833
p02_angular_local ||W2-M|| 8.3873 ||bias|| 18.0908 ||centered W3 error|| 2.2518
p03_angular_smooth ||W2-M|| 8.477 ||bias|| 20.7342 ||centered W3 error|| 2.2768
p04_angular_multiscale ||W2-M|| 8.5071 ||bias|| 17.3251 ||centered W3 error|| 2.2834
p05_linear_multiscale ||W2-M|| 8.6094 ||bias|| 17.8396 ||centered W3 error|| 2.1663
p06_uncentered_smooth ||W2-M|| 8.8738 ||bias|| 0.7071 ||centered W3 error|| 2.3795
p07_norm_smooth weight objective 31.943925376090075 -> 29.894143785577974 iterations 244
p07_norm_smooth ||W2-M|| 8.7701 ||bias|| 19.805 ||centered W3 error|| 2.2862
p08_norm_multiscale weight objective 26.525126942447827 -> 22.86514352907992 iterations 265
p08_norm_multiscale ||W2-M|| 8.914 ||bias|| 16.2336 ||centered W3 error|| 2.2945
p09_tensor_smooth gradient check 1.436757102180053e-10
p09_tensor_smooth weight tensor objective 24.64105948955374 -> 22.382958801698177 iterations 415
p09_tensor_smooth ||W2-M|| 8.5699 ||bias|| 20.8028 ||centered W3 error|| 2.2441
p10_tensor_multiscale gradient check 2.4925952621379643e-10
p10_tensor_multiscale weight tensor objective 18.594181781465302 -> 17.012800684062388 iterations 447
p10_tensor_multiscale ||W2-M|| 8.597 ||bias|| 17.3987 ||centered W3 error|| 2.2473
p11_tensor_affine gradient check 1.217754334870147e-10
p11_tensor_affine weight tensor objective 18.73449831413496 -> 17.687230995982766 iterations 707
p11_tensor_affine ||W2-M|| 8.573 ||bias|| 17.6195 ||centered W3 error|| 2.2424
INITIAL INDICES [81, 190, 160, 116, 65, 66, 132, 192, 39, 189, 56, 178, 193, 113, 19, 198, 140, 13, 64, 124, 169, 167, 163, 49]
Portfolio fixed: 12

[passes left 50 of 50; replies left 86 of 90; tool time used 96 s of 3600 s]
~~~~

### Step 5: Astra

The portfolio is fixed. I’ll compare all 12 candidates on the same 24 practice inputs, then compare three finalists on 120 additional inputs. I won’t change candidate weights after seeing results.

```execute
{"networks":["source"],"inputs":{"set":"practice","index":[81,190,160,116,65,66,132,192,39,189,56,178,193,113,19,198]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-8.511346817016602, -14.814018249511719, -9.266660690307617, -15.652867317199707, -5.678527355194092, 12.845596313476562, -7.127371311187744, 1.1863532066345215, -4.411423206329346, -9.569056510925293], [0.037119731307029724, -4.811131000518799, -1.968299388885498, -4.00452995300293, -1.8219565153121948, -6.290366172790527, 2.3914759159088135, -4.435239315032959, 8.813092231750488, -5.380370140075684], [-1.0216752290725708, -2.437742233276367, -0.6925173401832581, 1.8501511812210083, 2.037388324737549, -5.41113805770874, 0.4126136302947998, -4.443996429443359, -0.07251106202602386, -4.957139492034912], [3.9831206798553467, -3.7684855461120605, -0.3394184112548828, -0.27953457832336426, -2.4449262619018555, -6.095706939697266, 4.496300220489502, -10.211688995361328, -3.466339111328125, -11.526445388793945], [-9.689311981201172, -4.582685947418213, -6.041919708251953, -7.908658504486084, -5.185052871704102, 2.705270767211914, -6.481292247772217, 8.886812210083008, -3.7583532333374023, -0.2957119941711426], [-0.9448049664497375, -2.5185623168945312, -4.4330291748046875, -6.790355205535889, -3.8654298782348633, 2.7610297203063965, -0.8813820481300354, -2.5245823860168457, -3.736379384994507, -1.3119605779647827], [-6.479811668395996, -7.120696067810059, -9.761049270629883, -12.022104263305664, -11.03671932220459, -3.6260666847229004, -5.114818096160889, 4.9147467613220215, -5.172707557678223, 8.245646476745605], [-6.490749359130859, -6.885173797607422, -6.36454439163208, -8.004007339477539, -5.870602130889893, -3.222804069519043, -3.4933340549468994, 6.474107265472412, -2.9297962188720703, 3.9944541454315186], [-0.31159594655036926, -5.946573734283447, 4.057196617126465, -3.0738255977630615, 0.45210182666778564, -8.215804100036621, 3.5116870403289795, -10.749523162841797, -4.742135047912598, -8.0985746383667], [2.6608362197875977, -2.6972036361694336, -0.4414755702018738, -0.11863073706626892, -1.5354360342025757, -4.00421667098999, 2.4411168098449707, -6.345681667327881, -0.5681749582290649, -5.245388507843018], [-7.796730995178223, -5.171370983123779, -7.220124244689941, -8.260453224182129, -5.9306864738464355, 3.0477700233459473, -6.219113349914551, 7.63643741607666, -3.5947000980377197, 1.4404149055480957], [-4.763480186462402, -9.720675468444824, -5.821873664855957, -10.044597625732422, -3.747471809387207, 8.147994041442871, -4.499157428741455, 1.6111153364181519, -2.4529600143432617, -5.540165424346924], [2.451698064804077, 1.5464116334915161, -2.895275354385376, 3.5796732902526855, -4.071125030517578, -4.239773750305176, -0.6626797318458557, -11.716926574707031, -3.947293281555176, -5.580447196960449], [-7.553577899932861, -7.070301532745361, -6.159543991088867, -5.289256572723389, -3.791865825653076, 1.8252578973770142, -5.089477062225342, 7.603125095367432, -0.4495553970336914, -1.3357739448547363], [-0.3154085576534271, -2.3898773193359375, -2.5717880725860596, 5.65083742141
... [443 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll evaluate the path-weighted baseline on the same inputs.

```execute
{"networks":["/work/p00_path.npz"],"inputs":{"set":"practice","index":[81,190,160,116,65,66,132,192,39,189,56,178,193,113,19,198]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"p00_path__outputs": [[-6.828259468078613, -11.418243408203125, -12.292684555053711, -13.629484176635742, -2.8590121269226074, 10.245409965515137, -7.885084629058838, -0.6204087734222412, -5.700128555297852, -6.066079139709473], [0.4094908833503723, -4.751190185546875, -1.3225995302200317, -2.865365982055664, -0.7780296802520752, -4.912655830383301, -0.48702606558799744, -1.9272801876068115, 8.57043743133545, -5.0936360359191895], [-1.923431158065796, -1.038827896118164, -1.5832329988479614, 2.1181881427764893, 0.7183492183685303, -5.4381561279296875, 0.4821060597896576, -2.216932773590088, 1.3030121326446533, -4.229730606079102], [1.715928316116333, -3.531618595123291, -0.7946161031723022, 1.5303850173950195, -1.825797200202942, -6.156193733215332, 3.012956142425537, -9.805779457092285, -2.3276541233062744, -8.583659172058105], [-7.735884666442871, -4.70749044418335, -8.84432601928711, -5.283576488494873, -3.1750833988189697, 3.833923101425171, -7.122582912445068, 3.951481342315674, -3.559248447418213, -0.9234232902526855], [-0.5300660729408264, -2.411256790161133, -3.1798574924468994, -5.320448398590088, -3.1123664379119873, 3.357816696166992, -1.8603520393371582, -1.5536625385284424, -3.513413906097412, 0.23339641094207764], [-6.843430995941162, -8.918641090393066, -11.695666313171387, -13.811108589172363, -12.732868194580078, -1.2683773040771484, -7.256387710571289, 3.8368916511535645, -5.912067413330078, 7.496772766113281], [-7.336218357086182, -8.233481407165527, -8.71680736541748, -9.115188598632812, -7.480456829071045, -1.0278141498565674, -5.153359889984131, 4.2048468589782715, -3.670938491821289, 3.5439817905426025], [-0.26704251766204834, -4.22799825668335, 2.8167262077331543, -2.3735415935516357, 2.2440781593322754, -9.760834693908691, 3.089501142501831, -9.000443458557129, -5.545345783233643, -6.966798782348633], [1.057051420211792, -2.2751526832580566, -1.128657579421997, 1.6713594198226929, -1.8573933839797974, -4.202546119689941, 1.664289951324463, -5.731800556182861, -0.564704954624176, -5.074753284454346], [-6.807163238525391, -5.597988128662109, -9.799530029296875, -6.98730993270874, -5.257550239562988, 3.7894680500030518, -7.257640361785889, 3.616403102874756, -3.675797939300537, 0.865837574005127], [-3.597219467163086, -6.839818477630615, -7.326860427856445, -8.280367851257324, -2.291313886642456, 6.6227216720581055, -4.386363506317139, -0.6309938430786133, -3.898649215698242, -3.480536699295044], [0.23430882394313812, 2.563002586364746, -3.2276933193206787, 3.254951238632202, -4.962240695953369, -4.967232704162598, 0.5952678918838501, -10.280749320983887, -4.334178924560547, -5.029722690582275], [-6.169587135314941, -5.2365803718566895, -7.531326770782471, -3.618236780166626, -3.2167513370513916, 2.2933945655822754, -4.923454761505127, 2.6876015663146973, -0.5323641896247864, -1.5625715255737305], [-1.3011822700500488, -1.1452008485794067, -3.2729055881500244, 4.154504299163818, 
... [437 more characters in messages.jsonl]
~~~~

### Step 7: Astra

Next is the unsmoothed angular-metric candidate.

```execute
{"networks":["/work/p01_angular_white.npz"],"inputs":{"set":"practice","index":[81,190,160,116,65,66,132,192,39,189,56,178,193,113,19,198]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"p01_angular_white__outputs": [[-5.510690689086914, -11.471928596496582, -12.494123458862305, -13.729081153869629, -2.789924144744873, 11.071965217590332, -6.677509784698486, -1.3774610757827759, -5.012378215789795, -6.884767532348633], [1.0747164487838745, -5.399124622344971, -0.9931924939155579, -3.0881545543670654, -0.2760564684867859, -4.8648271560668945, 0.3737020194530487, -2.7568626403808594, 7.863653659820557, -5.602936744689941], [-1.448009729385376, -1.4158481359481812, -0.8420746326446533, 1.9650123119354248, 0.945045530796051, -4.981237411499023, 0.6100170016288757, -2.2993245124816895, 1.2239261865615845, -4.054649353027344], [2.767477512359619, -4.404663562774658, 0.06872499734163284, 1.2910139560699463, -1.6852933168411255, -5.557458877563477, 3.260308027267456, -10.075063705444336, -2.2728896141052246, -9.056863784790039], [-7.0673322677612305, -3.5616791248321533, -8.48973274230957, -4.3948798179626465, -2.4020464420318604, 3.746488571166992, -6.16332483291626, 4.063575267791748, -3.176414966583252, -0.38590559363365173], [0.09186436235904694, -2.7056331634521484, -2.6165597438812256, -5.157676696777344, -2.492845058441162, 3.072951555252075, -1.0881280899047852, -2.1240079402923584, -2.608863353729248, -0.343182235956192], [-5.9659528732299805, -7.261277675628662, -11.246801376342773, -12.709002494812012, -11.73825740814209, -1.5533195734024048, -6.145474910736084, 4.059508800506592, -5.063495635986328, 8.290243148803711], [-6.642478942871094, -6.455389499664307, -8.203320503234863, -7.990828990936279, -6.413859844207764, -1.5576564073562622, -4.033393383026123, 4.344398021697998, -3.090627431869507, 4.412281036376953], [0.4943082332611084, -4.9610185623168945, 3.162794828414917, -2.6842563152313232, 2.6261816024780273, -9.162544250488281, 3.231113910675049, -9.693143844604492, -5.279748916625977, -6.873201847076416], [1.8192793130874634, -2.922715663909912, -0.37888896465301514, 1.3830575942993164, -1.760263442993164, -3.735386848449707, 1.9107528924942017, -5.749966144561768, -0.7618347406387329, -5.173117637634277], [-6.064929962158203, -4.289191722869873, -9.393796920776367, -5.820500373840332, -4.346057891845703, 3.914119005203247, -6.196440696716309, 3.6655402183532715, -3.170642852783203, 1.1928223371505737], [-2.529252290725708, -6.759474754333496, -7.007183074951172, -8.189671516418457, -2.073122978210449, 6.84190559387207, -3.2364931106567383, -1.0610008239746094, -3.2627832889556885, -4.058051586151123], [1.2214380502700806, 2.2168593406677246, -2.738935708999634, 3.310134172439575, -4.897373676300049, -3.7326364517211914, 0.19562457501888275, -10.245416641235352, -4.389265060424805, -4.671667098999023], [-5.29715633392334, -4.041568756103516, -6.914318084716797, -2.895129919052124, -2.1698789596557617, 2.6039178371429443, -3.8356359004974365, 2.829594850540161, -0.28030693531036377, -1.2345311641693115], [-0.7369877099990845, -1.038425087928772, -2.4410831928253174, 3.974
... [451 more characters in messages.jsonl]
~~~~

### Step 8: Astra

Next is the local-smoothing angular candidate.

```execute
{"networks":["/work/p02_angular_local.npz"],"inputs":{"set":"practice","index":[81,190,160,116,65,66,132,192,39,189,56,178,193,113,19,198]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"p02_angular_local__outputs": [[-5.437573432922363, -13.234051704406738, -11.12877082824707, -12.942111015319824, -2.4360709190368652, 10.372400283813477, -6.0434889793396, -1.8738422393798828, -4.293290138244629, -8.407526016235352], [1.9036275148391724, -5.899849891662598, -0.19679833948612213, -3.567814826965332, 0.6958447098731995, -5.286888599395752, 1.2643076181411743, -4.182485103607178, 6.6444525718688965, -6.273604869842529], [-1.0693987607955933, -1.9795209169387817, -0.08910061419010162, 1.670343041419983, 1.0073069334030151, -4.7582621574401855, 0.7901633977890015, -2.646193027496338, 0.7703450918197632, -4.102695465087891], [3.1322529315948486, -5.194132328033447, 0.8407094478607178, 0.8001021146774292, -1.5866018533706665, -5.094965934753418, 3.1340253353118896, -10.296960830688477, -2.059868574142456, -9.498453140258789], [-7.67807674407959, -3.660590648651123, -7.260554313659668, -3.911407470703125, -2.0036683082580566, 3.546271800994873, -5.440609455108643, 4.312544345855713, -2.22420334815979, -0.6484973430633545], [0.5989499092102051, -2.7736549377441406, -2.05348801612854, -5.120849132537842, -1.835870385169983, 1.629797101020813, -0.27883851528167725, -4.3850321769714355, -2.339151620864868, -0.9177098274230957], [-5.334669589996338, -6.320393085479736, -10.193595886230469, -12.134709358215332, -10.043374061584473, -2.241110324859619, -5.16267728805542, 3.5311362743377686, -4.777502536773682, 8.764687538146973], [-6.477707862854004, -5.678275108337402, -7.0485453605651855, -7.386902332305908, -5.114205837249756, -2.182981014251709, -3.0887041091918945, 4.362000942230225, -2.628549337387085, 4.680602073669434], [0.7660354971885681, -5.633177280426025, 3.1435368061065674, -2.515395402908325, 2.6246590614318848, -9.182696342468262, 4.059622287750244, -10.924701690673828, -5.205002307891846, -7.362925052642822], [2.2381932735443115, -3.556514263153076, 0.26530200242996216, 0.6262774467468262, -1.6547600030899048, -3.5198097229003906, 1.8872244358062744, -6.38612699508667, -0.6914240717887878, -5.515966415405273], [-6.452289581298828, -4.1667799949646, -8.08046817779541, -5.466315746307373, -3.744877815246582, 3.746110200881958, -5.385521411895752, 3.866766929626465, -2.230259418487549, 0.9810863733291626], [-2.6668734550476074, -7.679053783416748, -6.087389945983887, -7.671205043792725, -1.6822611093521118, 6.12072229385376, -2.4908154010772705, -1.9689826965332031, -2.4336633682250977, -5.3291096687316895], [1.722853422164917, 1.3692848682403564, -2.218075752258301, 3.150193929672241, -4.621113300323486, -3.7375118732452393, 0.38104939460754395, -10.530967712402344, -4.775369644165039, -4.273893356323242], [-5.50724983215332, -4.405718803405762, -5.452297687530518, -2.5606393814086914, -1.6832937002182007, 2.4646785259246826, -3.01033353805542, 3.1950430870056152, 0.33268073201179504, -1.5621649026870728], [-0.05217583477497101, -1.5651671886444092, -1.302658200263977, 3.229785680770
... [438 more characters in messages.jsonl]
~~~~

### Step 9: Astra

Next is the broader-smoothing angular candidate.

```execute
{"networks":["/work/p03_angular_smooth.npz"],"inputs":{"set":"practice","index":[81,190,160,116,65,66,132,192,39,189,56,178,193,113,19,198]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"p03_angular_smooth__outputs": [[-6.466287612915039, -14.910768508911133, -10.170225143432617, -12.749333381652832, -3.205519676208496, 9.382349967956543, -6.717737674713135, -2.4844744205474854, -3.268038034439087, -9.648259162902832], [1.894199013710022, -6.283817291259766, 0.22461248934268951, -3.6098077297210693, 0.712205708026886, -5.3087286949157715, 1.5857471227645874, -4.62591552734375, 6.360585689544678, -6.162253379821777], [-1.0406556129455566, -2.5490429401397705, 0.10792610049247742, 1.7522952556610107, 0.9579158425331116, -4.874420642852783, 0.8913174271583557, -3.1669907569885254, 0.6286730766296387, -4.1753034591674805], [2.986396551132202, -5.881840229034424, 1.1003639698028564, 0.8805103302001953, -1.4872994422912598, -4.896074295043945, 2.8936009407043457, -10.531072616577148, -1.9904097318649292, -9.543011665344238], [-8.499588012695312, -4.249319076538086, -6.840389251708984, -3.8058366775512695, -2.6328506469726562, 3.1448512077331543, -5.400780200958252, 4.500359058380127, -1.3053367137908936, -0.6391381025314331], [0.6044493317604065, -3.168696880340576, -1.84015691280365, -5.139992713928223, -1.9322659969329834, 1.1785980463027954, -0.017211370170116425, -4.894700527191162, -2.6877894401550293, -0.9777131080627441], [-5.245349884033203, -6.094299793243408, -9.727765083312988, -11.986414909362793, -9.366266250610352, -2.27819561958313, -4.612954616546631, 3.4660305976867676, -5.22226619720459, 8.640565872192383], [-6.681946754455566, -5.8737077713012695, -6.627954483032227, -7.303852558135986, -5.290406703948975, -2.2247965335845947, -3.0180866718292236, 4.34867000579834, -2.7099990844726562, 4.573166370391846], [0.6797553896903992, -6.135501861572266, 3.8619205951690674, -2.5783393383026123, 2.38246488571167, -9.189923286437988, 4.012802600860596, -11.145689010620117, -5.1572747230529785, -7.867160320281982], [2.1966519355773926, -4.01007604598999, 0.31181836128234863, 0.47261640429496765, -1.5548135042190552, -3.6079540252685547, 1.8276947736740112, -6.835586071014404, -0.7136023044586182, -5.6040873527526855], [-7.067987442016602, -4.455326557159424, -7.720034599304199, -5.443702220916748, -4.106632232666016, 3.4561800956726074, -5.272696018218994, 4.016119480133057, -1.4955172538757324, 0.9097439050674438], [-3.136033535003662, -8.638100624084473, -5.450666904449463, -7.2774457931518555, -2.1990838050842285, 5.724349021911621, -2.7674238681793213, -2.4197421073913574, -1.8176720142364502, -6.059900760650635], [1.8869719505310059, 0.7587637901306152, -1.9270744323730469, 3.2608020305633545, -4.201716899871826, -4.029874801635742, 0.49416279792785645, -10.955577850341797, -5.209017753601074, -4.128749370574951], [-6.16847038269043, -5.260998725891113, -5.02601432800293, -2.4568557739257812, -2.102262020111084, 2.0120866298675537, -3.049180030822754, 3.0746567249298096, 1.1307893991470337, -2.0983879566192627], [-0.05075256526470184, -2.012249708175659, -1.1489883661270142, 3.
... [450 more characters in messages.jsonl]
~~~~

### Step 10: Astra

Next is the multiscale angular candidate.

```execute
{"networks":["/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[81,190,160,116,65,66,132,192,39,189,56,178,193,113,19,198]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"p04_angular_multiscale__outputs": [[-7.127453327178955, -15.407578468322754, -10.37882137298584, -12.829394340515137, -3.8482918739318848, 8.53232479095459, -7.641137599945068, -2.9749844074249268, -2.7061965465545654, -9.411079406738281], [1.6265249252319336, -6.0128045082092285, 0.0413735955953598, -3.4769392013549805, 0.34268268942832947, -5.10026741027832, 1.4874684810638428, -3.9604005813598633, 6.499554634094238, -5.837364673614502], [-1.2293545007705688, -2.354297399520874, -0.12109223008155823, 1.8686928749084473, 0.8342509269714355, -4.724076271057129, 0.7577856779098511, -2.873124361038208, 0.8963146805763245, -4.124500274658203], [2.9584128856658936, -5.572282791137695, 0.7565752863883972, 0.9991910457611084, -1.5322493314743042, -5.112720966339111, 2.9798429012298584, -10.52218246459961, -2.063722848892212, -9.418078422546387], [-8.812139511108398, -4.441238880157471, -7.004151344299316, -3.7936103343963623, -3.1183664798736572, 2.8767385482788086, -5.9147562980651855, 4.49035120010376, -0.9548832774162292, -0.432781845331192], [0.44280579686164856, -2.941114902496338, -2.0079007148742676, -5.0457763671875, -2.063491106033325, 1.5135914087295532, -0.28598374128341675, -4.177187919616699, -2.7154414653778076, -0.7476370334625244], [-5.247772693634033, -6.252501964569092, -9.981176376342773, -11.92988109588623, -9.744032859802246, -2.116501808166504, -4.852480411529541, 3.794456720352173, -5.565426349639893, 8.25430965423584], [-6.701257705688477, -6.013773441314697, -7.045556545257568, -7.291602611541748, -5.9568190574646, -2.1639022827148438, -3.539468288421631, 4.3021416664123535, -2.9742238521575928, 4.504120826721191], [0.25136634707450867, -5.638694763183594, 3.5962677001953125, -2.61496901512146, 2.4126503467559814, -9.467389106750488, 3.96964955329895, -10.63785171508789, -5.165708541870117, -7.822696208953857], [2.1444685459136963, -3.7859950065612793, 0.18463484942913055, 0.6844969987869263, -1.592574119567871, -3.5574374198913574, 1.86836838722229, -6.458169937133789, -0.7708094716072083, -5.562925338745117], [-7.304631233215332, -4.744387149810791, -7.857293605804443, -5.4248151779174805, -4.541478633880615, 3.2236528396606445, -5.679893970489502, 3.928762435913086, -1.4141006469726562, 0.9879224300384521], [-3.4286344051361084, -8.681312561035156, -5.806280136108398, -7.172738552093506, -2.6734843254089355, 5.496490955352783, -3.4792087078094482, -2.601907968521118, -1.510378122329712, -5.784914016723633], [1.91536283493042, 0.9335198402404785, -2.1223111152648926, 3.2527449131011963, -4.135779857635498, -3.920297145843506, 0.535243570804596, -10.65562629699707, -5.254616737365723, -4.457307815551758], [-6.584120750427246, -5.514235973358154, -5.351504325866699, -2.3704657554626465, -2.654172897338867, 1.7262420654296875, -3.5098025798797607, 3.072748899459839, 1.3738470077514648, -1.9689611196517944], [-0.059197232127189636, -2.011536121368408, -1.4658595323562622, 3.534687757
... [442 more characters in messages.jsonl]
~~~~

### Step 11: Astra

Next is the multiscale candidate with stronger linear-path weighting.

```execute
{"networks":["/work/p05_linear_multiscale.npz"],"inputs":{"set":"practice","index":[81,190,160,116,65,66,132,192,39,189,56,178,193,113,19,198]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"p05_linear_multiscale__outputs": [[-6.865411758422852, -14.38879108428955, -9.503942489624023, -12.741530418395996, -2.8843178749084473, 8.408960342407227, -7.677531719207764, -1.83674156665802, -1.9673432111740112, -8.740498542785645], [1.6566252708435059, -5.770346641540527, -0.1056210845708847, -3.4719293117523193, 0.10875207930803299, -5.378823280334473, 1.360675573348999, -3.5659403800964355, 6.567002296447754, -5.3396830558776855], [-1.168218731880188, -2.62559175491333, -0.08146262168884277, 1.8751859664916992, 0.8370628952980042, -4.606250762939453, 0.7767597436904907, -3.013828754425049, 1.051932454109192, -4.33469295501709], [3.0615034103393555, -5.43628454208374, 0.7753493189811707, 0.9336280822753906, -1.632851243019104, -4.944145202636719, 2.82181453704834, -10.119535446166992, -1.9127262830734253, -9.012843132019043], [-8.90017318725586, -4.725367546081543, -6.960224151611328, -4.368168830871582, -2.556225061416626, 2.985088348388672, -6.245999813079834, 4.324611186981201, -0.7577999234199524, -1.0099490880966187], [0.7038813829421997, -2.389488935470581, -1.7539359331130981, -4.756251811981201, -1.746008038520813, 1.0714632272720337, -0.19854940474033356, -3.967564582824707, -1.874526023864746, -0.5962029695510864], [-5.367002964019775, -6.343900203704834, -10.185893058776855, -11.914179801940918, -10.106942176818848, -2.131929397583008, -5.042341709136963, 3.7406013011932373, -5.3910746574401855, 8.359060287475586], [-6.8447065353393555, -6.418307781219482, -7.062682151794434, -7.498825550079346, -5.890585422515869, -2.057159423828125, -3.6738030910491943, 4.301748752593994, -2.8641605377197266, 4.3580145835876465], [0.3911899924278259, -5.754871845245361, 3.7897989749908447, -2.624232769012451, 2.3799710273742676, -9.076674461364746, 3.6780478954315186, -10.459099769592285, -4.9657816886901855, -7.8468403816223145], [2.2461671829223633, -3.9550259113311768, 0.18238019943237305, 0.6444692611694336, -1.7687456607818604, -3.521944522857666, 1.9106543064117432, -6.653012275695801, -0.7632485628128052, -5.653439521789551], [-7.343655586242676, -4.954102516174316, -7.844113349914551, -5.847612380981445, -4.157963275909424, 3.2828712463378906, -5.966345310211182, 3.863905191421509, -1.0447919368743896, 0.5838730335235596], [-3.1169536113739014, -8.388707160949707, -5.244276523590088, -7.344175815582275, -2.003330945968628, 5.374399662017822, -3.4556796550750732, -2.1043033599853516, -0.8724314570426941, -5.667333602905273], [2.048190116882324, 0.6695733070373535, -2.1229207515716553, 3.3123037815093994, -4.319732189178467, -4.068791389465332, 0.6724875569343567, -10.858011245727539, -5.165460109710693, -4.295458793640137], [-6.432701110839844, -5.430630207061768, -5.056253433227539, -2.576855182647705, -2.258180856704712, 1.5370728969573975, -3.5452754497528076, 3.1762800216674805, 2.0830328464508057, -2.0626771450042725], [-0.008541153743863106, -2.1908295154571533, -1.6021332740783691, 3.
... [454 more characters in messages.jsonl]
~~~~

### Step 12: Astra

Next is the candidate that protects the weight-norm direction while retaining the original bias.

```execute
{"networks":["/work/p06_uncentered_smooth.npz"],"inputs":{"set":"practice","index":[81,190,160,116,65,66,132,192,39,189,56,178,193,113,19,198]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"p06_uncentered_smooth__outputs": [[-6.907958030700684, -14.822113990783691, -10.96530818939209, -12.96575927734375, -3.5528788566589355, 9.828584671020508, -7.862179279327393, -1.539441704750061, -4.085971832275391, -8.927225112915039], [1.3519988059997559, -4.767318248748779, -0.9314281940460205, -2.9915292263031006, -0.02669617533683777, -4.255526542663574, 0.3811904191970825, -2.6177423000335693, 7.226611614227295, -5.497342586517334], [-1.190726637840271, -1.2892574071884155, -0.961164116859436, 1.7813175916671753, 0.5618422627449036, -4.21580171585083, 0.4386022686958313, -2.119812488555908, 1.441313624382019, -4.335572242736816], [2.547830820083618, -3.9043493270874023, -0.6466149687767029, 1.2140377759933472, -2.0274784564971924, -5.254236221313477, 2.737658739089966, -9.806327819824219, -2.1357505321502686, -9.002250671386719], [-8.52332592010498, -4.8300700187683105, -7.406725883483887, -3.8876535892486572, -2.881770610809326, 3.0658650398254395, -6.025008678436279, 4.730960369110107, -2.093953847885132, -0.4659861922264099], [-0.07960741221904755, -2.5646979808807373, -3.4786908626556396, -5.568355083465576, -3.050783634185791, 3.8325695991516113, -1.9249653816223145, -2.053527355194092, -3.182305335998535, -0.30016374588012695], [-5.120962619781494, -6.823744297027588, -10.998430252075195, -12.04212474822998, -10.565067291259766, -1.3993698358535767, -5.589502811431885, 4.273383617401123, -5.3072052001953125, 7.7303667068481445], [-6.768111705780029, -7.581904411315918, -8.047553062438965, -7.890321254730225, -6.9123454093933105, -1.237285852432251, -4.389016628265381, 4.912134170532227, -2.968721628189087, 3.6164350509643555], [-2.456354856491089, -4.259836196899414, 2.087477207183838, -3.445051431655884, 0.48607778549194336, -10.531532287597656, 1.797480583190918, -10.979461669921875, -4.438609600067139, -9.686681747436523], [1.9520642757415771, -2.4627134799957275, -0.8138955235481262, 1.1634490489959717, -1.9608197212219238, -3.1601622104644775, 1.5389728546142578, -5.618688583374023, -0.6271021962165833, -5.166204452514648], [-7.0533246994018555, -5.173013687133789, -8.314812660217285, -5.4402594566345215, -4.432702541351318, 3.3532204627990723, -5.935777187347412, 4.200663089752197, -2.323420763015747, 1.0516868829727173], [-3.5819039344787598, -8.571192741394043, -6.682387828826904, -7.576187610626221, -2.6950297355651855, 6.537235260009766, -4.297357082366943, -0.9741711616516113, -2.6706979274749756, -5.155257225036621], [1.9149978160858154, 1.7377800941467285, -2.8374626636505127, 3.265850067138672, -4.641258716583252, -3.5766639709472656, 0.41545334458351135, -10.368368148803711, -4.641351699829102, -4.706085205078125], [-6.304782390594482, -5.513608455657959, -5.812938690185547, -2.4465205669403076, -2.5652945041656494, 2.1253223419189453, -3.8773114681243896, 3.8424596786499023, 0.26681458950042725, -1.48490309715271], [0.014606790617108345, -1.149046778678894, -2.055475711822
... [459 more characters in messages.jsonl]
~~~~

### Step 13: Astra

Next is the smooth-metric, row-norm-preserving candidate.

```execute
{"networks":["/work/p07_norm_smooth.npz"],"inputs":{"set":"practice","index":[81,190,160,116,65,66,132,192,39,189,56,178,193,113,19,198]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"p07_norm_smooth__outputs": [[-7.4412455558776855, -15.84238052368164, -10.399884223937988, -13.35111141204834, -4.021336078643799, 8.197344779968262, -7.187204360961914, -3.5383291244506836, -3.642676591873169, -10.386702537536621], [1.9919190406799316, -6.200997352600098, 0.04661242663860321, -3.7500832080841064, 0.5623093247413635, -5.555872917175293, 1.3952133655548096, -4.843968868255615, 6.511153697967529, -6.154821872711182], [-1.2286114692687988, -2.088024139404297, -0.16554231941699982, 1.9073975086212158, 1.0500437021255493, -5.198493003845215, 0.8454229235649109, -3.296741485595703, 0.4217144250869751, -4.103229999542236], [2.8668272495269775, -5.467166423797607, 0.9106448292732239, 0.833125114440918, -1.6889017820358276, -5.007304668426514, 3.010619640350342, -10.490528106689453, -2.431150197982788, -9.193442344665527], [-8.760608673095703, -4.312089920043945, -6.948101997375488, -4.10103178024292, -2.483304262161255, 2.4581637382507324, -5.729358196258545, 4.099856853485107, -1.555281639099121, -0.9682794809341431], [0.590730607509613, -3.001810073852539, -1.9916385412216187, -5.098653793334961, -1.940233826637268, 1.0154504776000977, -0.03566008061170578, -4.9626054763793945, -2.836313486099243, -0.8685885667800903], [-5.745702743530273, -6.286382675170898, -10.332999229431152, -12.49706745147705, -9.917549133300781, -3.2084670066833496, -5.311951637268066, 3.0723230838775635, -5.388339042663574, 8.430461883544922], [-7.126986503601074, -5.693822860717773, -7.288944244384766, -7.592759609222412, -5.645204067230225, -3.0897467136383057, -3.4981298446655273, 3.9279327392578125, -2.904639482498169, 4.175729274749756], [0.48189210891723633, -5.801855564117432, 3.530928373336792, -2.7727560997009277, 2.035381317138672, -9.616362571716309, 4.085989952087402, -11.449921607971191, -5.664866924285889, -7.822612285614014], [2.0649049282073975, -3.755948066711426, 0.26033490896224976, 0.5809242725372314, -1.557021141052246, -3.636828660964966, 2.0188958644866943, -6.847085475921631, -1.202481985092163, -5.446694374084473], [-7.297511100769043, -4.290356159210205, -7.882637977600098, -5.501975059509277, -3.995331287384033, 2.7946109771728516, -5.605273723602295, 3.60819149017334, -1.6806563138961792, 0.6746745109558105], [-3.636232614517212, -9.039385795593262, -5.727284908294678, -7.587425231933594, -2.565115451812744, 4.965679168701172, -2.9702184200286865, -3.0950357913970947, -2.0934786796569824, -6.429678440093994], [1.805180549621582, 0.8531044721603394, -2.144104242324829, 3.3872227668762207, -4.216865062713623, -4.029001712799072, 0.61899334192276, -11.289960861206055, -5.570029258728027, -4.36598014831543], [-6.328549861907959, -5.308157444000244, -5.118108749389648, -2.7203710079193115, -2.0599758625030518, 1.4671801328659058, -3.1850812435150146, 2.7283802032470703, 0.9452303647994995, -2.549558401107788], [-0.23155055940151215, -1.5331345796585083, -1.5472172498703003, 3.5029354095458984
... [438 more characters in messages.jsonl]
~~~~

### Step 14: Astra

Next is the multiscale, row-norm-preserving candidate.

```execute
{"networks":["/work/p08_norm_multiscale.npz"],"inputs":{"set":"practice","index":[81,190,160,116,65,66,132,192,39,189,56,178,193,113,19,198]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"p08_norm_multiscale__outputs": [[-8.382458686828613, -16.482690811157227, -10.915908813476562, -13.873562812805176, -4.837380886077881, 7.052178382873535, -8.0990629196167, -4.453204154968262, -3.296102285385132, -10.383620262145996], [1.5160748958587646, -5.814903736114502, -0.20513835549354553, -3.8213303089141846, 0.08100391179323196, -5.3335490226745605, 1.173262119293213, -4.2283477783203125, 6.963268280029297, -5.9051337242126465], [-1.4599604606628418, -1.9208953380584717, -0.3325272798538208, 2.046882152557373, 0.8983718752861023, -4.958132743835449, 0.7097583413124084, -3.0081470012664795, 0.7140069603919983, -3.9742696285247803], [2.746891736984253, -5.169915676116943, 0.6014277935028076, 0.9352415800094604, -1.7632502317428589, -5.289462566375732, 3.1550707817077637, -10.600225448608398, -2.608438730239868, -9.06588363647461], [-9.126392364501953, -4.511064529418945, -7.13100528717041, -4.128678321838379, -2.949631690979004, 2.201676368713379, -6.2622389793396, 3.9693899154663086, -1.1998426914215088, -0.7219853401184082], [0.43780848383903503, -2.829367160797119, -2.1547343730926514, -5.059205055236816, -2.138071060180664, 1.2963906526565552, -0.3309660255908966, -4.417087554931641, -2.8766491413116455, -0.7428244352340698], [-5.889476776123047, -6.635073184967041, -10.719961166381836, -12.547520637512207, -10.308150291442871, -3.0729622840881348, -5.640820026397705, 3.4661946296691895, -5.789755344390869, 7.976183891296387], [-7.160418510437012, -5.944639682769775, -7.784756660461426, -7.5773606300354, -6.4890313148498535, -2.959184169769287, -4.078229904174805, 3.8838071823120117, -3.148000478744507, 4.042369842529297], [0.013985808938741684, -5.409788608551025, 3.3696935176849365, -3.1964972019195557, 2.061204195022583, -10.175162315368652, 3.9157612323760986, -11.002256393432617, -5.486147880554199, -7.914632797241211], [1.9582219123840332, -3.5752344131469727, 0.04734261333942413, 0.7846008539199829, -1.6171845197677612, -3.636035680770874, 2.119722843170166, -6.572991847991943, -1.298994541168213, -5.380954265594482], [-7.541100025177002, -4.559728145599365, -8.056367874145508, -5.504258632659912, -4.391648769378662, 2.532381057739258, -5.988145351409912, 3.420598030090332, -1.5869766473770142, 0.6800435781478882], [-4.1989359855651855, -9.249825477600098, -6.182154178619385, -7.779431343078613, -3.08719539642334, 4.532540798187256, -3.6792337894439697, -3.4194395542144775, -1.8667254447937012, -6.311413288116455], [1.7789132595062256, 0.8145159482955933, -2.3509325981140137, 3.289329767227173, -4.142665386199951, -3.95628023147583, 0.627344012260437, -11.062751770019531, -5.747681617736816, -4.811580181121826], [-6.79838228225708, -5.604151248931885, -5.517065048217773, -2.680473566055298, -2.61742901802063, 1.200734257698059, -3.7015020847320557, 2.60713529586792, 1.2582435607910156, -2.4650425910949707], [-0.4478318393230438, -1.5665267705917358, -1.8350062370300293, 3.597034692
... [447 more characters in messages.jsonl]
~~~~

### Step 15: Astra

Next is the smooth-metric weight-tensor candidate.

```execute
{"networks":["/work/p09_tensor_smooth.npz"],"inputs":{"set":"practice","index":[81,190,160,116,65,66,132,192,39,189,56,178,193,113,19,198]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"p09_tensor_smooth__outputs": [[-6.583061218261719, -14.368990898132324, -9.185921669006348, -12.857392311096191, -2.8698580265045166, 9.002460479736328, -6.02301549911499, -3.163346767425537, -2.759552240371704, -9.556062698364258], [2.066887617111206, -5.986993312835693, 0.43345898389816284, -3.76395583152771, 0.593945324420929, -5.528502941131592, 1.7821877002716064, -5.178355693817139, 6.6853814125061035, -6.43481969833374], [-1.062743902206421, -2.5614356994628906, 0.07402236759662628, 1.7717905044555664, 0.8382090330123901, -5.006272315979004, 0.8812166452407837, -3.6370034217834473, 0.7343061566352844, -4.38740873336792], [3.069120168685913, -5.7606329917907715, 1.2607061862945557, 0.8113011121749878, -1.542332410812378, -4.854621410369873, 3.0441396236419678, -10.906173706054688, -2.174666404724121, -9.688345909118652], [-8.249890327453613, -4.209641456604004, -6.699082374572754, -4.076700687408447, -2.4977922439575195, 3.4033303260803223, -5.12117862701416, 4.017172336578369, -0.8456763029098511, -0.8768980503082275], [0.7269988656044006, -2.9431800842285156, -1.6105726957321167, -5.076374053955078, -1.807511329650879, 1.3980218172073364, 0.2645736336708069, -4.951089859008789, -2.4992239475250244, -1.0493239164352417], [-5.035976409912109, -5.824782371520996, -9.327526092529297, -11.655463218688965, -9.058213233947754, -1.4950724840164185, -4.3870463371276855, 3.0535244941711426, -4.0738067626953125, 8.3406982421875], [-6.508334159851074, -5.845729351043701, -6.265944004058838, -7.03821325302124, -5.16459321975708, -1.539692997932434, -2.825974464416504, 4.0927534103393555, -2.0046610832214355, 4.297097206115723], [0.8773033022880554, -5.841977119445801, 3.8910446166992188, -2.7871007919311523, 2.3964297771453857, -8.994874954223633, 3.980990171432495, -11.835457801818848, -4.942588806152344, -8.075396537780762], [2.3037068843841553, -3.9528753757476807, 0.3024677634239197, 0.5126404762268066, -1.7682406902313232, -3.7148351669311523, 1.9392645359039307, -7.143469333648682, -0.9916210770606995, -5.6541948318481445], [-6.8471574783325195, -4.459890842437744, -7.5547404289245605, -5.631657123565674, -3.941164016723633, 3.763481855392456, -5.030580997467041, 3.730895757675171, -0.9550313353538513, 0.745000958442688], [-3.186300277709961, -8.290507316589355, -4.9711809158325195, -7.307361602783203, -1.9885090589523315, 5.556140422821045, -2.4339983463287354, -2.5820789337158203, -1.5284192562103271, -6.0633931159973145], [1.914738416671753, 0.47456368803977966, -1.756808876991272, 3.0423266887664795, -4.329441547393799, -4.250751495361328, 0.663246214389801, -11.461050033569336, -5.270427703857422, -4.142667770385742], [-5.949593544006348, -5.2005228996276855, -4.857387542724609, -2.6684999465942383, -2.077094793319702, 2.214721202850342, -2.70847225189209, 2.8346571922302246, 1.4879531860351562, -2.1746997833251953], [-0.09361109137535095, -2.2054250240325928, -1.212214708328247, 3.44707226753
... [443 more characters in messages.jsonl]
~~~~

### Step 16: Astra

Next is the multiscale weight-tensor candidate.

```execute
{"networks":["/work/p10_tensor_multiscale.npz"],"inputs":{"set":"practice","index":[81,190,160,116,65,66,132,192,39,189,56,178,193,113,19,198]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"p10_tensor_multiscale__outputs": [[-7.257106781005859, -15.160418510437012, -9.534887313842773, -13.018661499023438, -3.5403428077697754, 8.281604766845703, -7.012389659881592, -3.7256405353546143, -2.566228151321411, -9.456686973571777], [1.6963732242584229, -5.804964542388916, 0.27658891677856445, -3.6099212169647217, 0.2880181670188904, -5.293268203735352, 1.6858000755310059, -4.4713826179504395, 6.766508102416992, -6.143761157989502], [-1.2520051002502441, -2.4001355171203613, -0.14866113662719727, 1.9110016822814941, 0.6966163516044617, -4.813824653625488, 0.7802812457084656, -3.2753963470458984, 1.0056664943695068, -4.28924036026001], [2.995692491531372, -5.4501519203186035, 0.8901358842849731, 0.9294631481170654, -1.6248279809951782, -5.015225410461426, 3.134369373321533, -10.831283569335938, -2.247091054916382, -9.518714904785156], [-8.604713439941406, -4.553666591644287, -6.929163932800293, -4.09518575668335, -2.975146770477295, 3.149360418319702, -5.695455074310303, 3.7585108280181885, -0.7268642783164978, -0.7937495708465576], [0.585004448890686, -2.8256120681762695, -1.7189440727233887, -4.93494176864624, -1.9582375288009644, 1.6557669639587402, -0.010060720145702362, -4.279970645904541, -2.4982876777648926, -0.8594623804092407], [-5.0423994064331055, -6.155886173248291, -9.606546401977539, -11.633671760559082, -9.433648109436035, -1.5923444032669067, -4.714128017425537, 3.4320199489593506, -4.533606052398682, 8.036224365234375], [-6.527360916137695, -6.209088325500488, -6.7566728591918945, -7.0773210525512695, -5.820580959320068, -1.6419721841812134, -3.3752481937408447, 4.071986198425293, -2.34968900680542, 4.181987285614014], [0.4383077621459961, -5.480862140655518, 3.6657025814056396, -2.870915174484253, 2.397873640060425, -9.275931358337402, 3.8922231197357178, -11.148735046386719, -4.965994358062744, -7.99799919128418], [2.207843065261841, -3.799285888671875, 0.15482591092586517, 0.6969332695007324, -1.8283456563949585, -3.6135101318359375, 1.9654734134674072, -6.728634357452393, -0.9909875988960266, -5.549359321594238], [-7.076479911804199, -4.8820719718933105, -7.769065856933594, -5.655908584594727, -4.376248359680176, 3.5665621757507324, -5.489017009735107, 3.5529747009277344, -0.9870637059211731, 0.7294548749923706], [-3.5088605880737305, -8.584017753601074, -5.341266632080078, -7.320188045501709, -2.425203800201416, 5.251277923583984, -3.1617062091827393, -2.965588092803955, -1.47330904006958, -5.938052177429199], [1.9594120979309082, 0.6716976165771484, -2.010050058364868, 3.0205466747283936, -4.30544376373291, -4.150558948516846, 0.7275604009628296, -11.162483215332031, -5.305233478546143, -4.451131343841553], [-6.356849670410156, -5.577005863189697, -5.279989242553711, -2.6685242652893066, -2.5889337062835693, 1.9902015924453735, -3.2224104404449463, 2.6344733238220215, 1.578094720840454, -2.1478140354156494], [-0.10350868105888367, -2.1799912452697754, -1.5011180639266968,
... [455 more characters in messages.jsonl]
~~~~

### Step 17: Astra

Next is the affine weight-tensor candidate.

```execute
{"networks":["/work/p11_tensor_affine.npz"],"inputs":{"set":"practice","index":[81,190,160,116,65,66,132,192,39,189,56,178,193,113,19,198]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"p11_tensor_affine__outputs": [[-7.310755252838135, -14.982226371765137, -9.42408275604248, -12.99329662322998, -3.17096209526062, 8.103947639465332, -7.115856647491455, -3.594684600830078, -2.6820859909057617, -9.327997207641602], [1.7181369066238403, -5.711538791656494, 0.1347995549440384, -3.612682342529297, 0.33868125081062317, -5.4204301834106445, 1.598467230796814, -4.413157939910889, 6.899302959442139, -6.020097732543945], [-1.2868596315383911, -2.2557921409606934, -0.20739443600177765, 1.9224802255630493, 0.8645298480987549, -5.0282883644104, 0.8294770121574402, -3.522181987762451, 1.003722906112671, -4.488953590393066], [2.701580762863159, -5.179615497589111, 0.8522191047668457, 0.9466921091079712, -1.4418057203292847, -5.183942794799805, 3.125480890274048, -11.044776916503906, -2.048535108566284, -9.579092025756836], [-8.713249206542969, -4.479609489440918, -6.822604179382324, -4.077657222747803, -2.742896556854248, 3.020826578140259, -5.704508304595947, 3.864733934402466, -0.9782609343528748, -0.6200512647628784], [0.47180089354515076, -2.6800918579101562, -1.8225326538085938, -5.035831451416016, -1.8846361637115479, 1.5182971954345703, -0.20425020158290863, -4.581798076629639, -2.710707187652588, -0.8050482273101807], [-4.886168003082275, -6.36411190032959, -9.673442840576172, -11.889288902282715, -9.426259994506836, -1.8055692911148071, -4.575514793395996, 3.3595612049102783, -4.893332004547119, 8.222052574157715], [-6.4192938804626465, -6.334192276000977, -6.746403217315674, -7.366709232330322, -5.671141147613525, -1.8102160692214966, -3.2702126502990723, 3.9479293823242188, -2.5727226734161377, 4.35768461227417], [0.19060908257961273, -5.27239990234375, 3.6675148010253906, -2.7817978858947754, 2.423778772354126, -9.783278465270996, 4.104130744934082, -11.624155044555664, -4.769169330596924, -8.245781898498535], [2.01935076713562, -3.6438241004943848, 0.08183225989341736, 0.6533851623535156, -1.6448594331741333, -3.7737598419189453, 2.0560078620910645, -7.1053547859191895, -0.7118503451347351, -5.784704685211182], [-7.139636039733887, -4.810458183288574, -7.667805194854736, -5.661561965942383, -4.169852256774902, 3.4375979900360107, -5.474670886993408, 3.636105537414551, -1.232776403427124, 0.9014914035797119], [-3.6786043643951416, -8.483277320861816, -5.236615180969238, -7.356262683868408, -2.1185483932495117, 5.0070929527282715, -3.2847588062286377, -3.10386323928833, -1.753205418586731, -5.831706523895264], [1.7766435146331787, 0.9596958160400391, -2.0904617309570312, 3.0248031616210938, -4.190525531768799, -4.274106502532959, 0.7709758281707764, -11.206808090209961, -5.081180572509766, -4.645118236541748], [-6.4918389320373535, -5.511694431304932, -5.155389308929443, -2.6417720317840576, -2.304842233657837, 1.7575392723083496, -3.2135703563690186, 2.6456058025360107, 1.3115208148956299, -1.984466314315796], [-0.2165023237466812, -1.8989756107330322, -1.565183162689209, 3.5623495578
... [443 more characters in messages.jsonl]
~~~~

### Step 18: Astra

I’ll complete the initial comparison with the remaining eight inputs, starting with the source and baseline.

```execute
{"networks":["source","/work/p00_path.npz"],"inputs":{"set":"practice","index":[140,13,64,124,169,167,163,49]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[8.76435375213623, -4.515932559967041, -1.4584861993789673, -0.37635257840156555, -6.695435047149658, -6.341978549957275, 3.484518527984619, -16.844533920288086, -4.35056209564209, -11.562755584716797], [-1.5076700448989868, 13.712013244628906, -9.271039009094238, -1.3711864948272705, -6.138393878936768, -6.70279598236084, -1.8078023195266724, -13.185188293457031, -6.303693771362305, -7.198573589324951], [-8.65893268585205, -6.84942626953125, -7.237433910369873, -7.482388019561768, -5.273679733276367, 1.0931141376495361, -5.763539791107178, 6.9083380699157715, -1.987918496131897, 0.8517278432846069], [-1.7124595642089844, -7.586874008178711, 0.42741405963897705, -2.4138224124908447, 5.044557094573975, -15.994479179382324, 8.884650230407715, -13.408622741699219, -8.627838134765625, -12.376160621643066], [-4.237668991088867, -4.532489776611328, -7.544102668762207, -9.253436088562012, -7.047127723693848, -2.127653121948242, -3.5996274948120117, 3.4288840293884277, -5.299851894378662, 5.843475818634033], [7.398774147033691, -4.734314441680908, 0.7657530903816223, -0.9747414588928223, -2.7225944995880127, -8.232590675354004, 3.0485010147094727, -13.950368881225586, -3.499391555786133, -10.706077575683594], [2.364553928375244, -2.134004831314087, 0.2509974241256714, 0.42105022072792053, -2.411667823791504, -4.481102466583252, 2.0989654064178467, -7.136455059051514, -2.578153133392334, -5.736104965209961], [-1.4671211242675781, -8.85855484008789, -5.118982791900635, -8.656733512878418, -3.660374641418457, -6.658918380737305, -2.8377606868743896, -4.290849685668945, 9.969491958618164, -5.900262832641602]], "p00_path__outputs": [[5.1925249099731445, -2.7448301315307617, -1.4068446159362793, 1.0411322116851807, -8.125576972961426, -6.908191680908203, 3.2195897102355957, -17.57282829284668, -2.8491289615631104, -11.28149700164795], [-4.3092265129089355, 11.699363708496094, -6.295598030090332, 3.0099105834960938, -6.8226447105407715, -7.910759925842285, -1.7871617078781128, -16.35810089111328, -6.838002681732178, -8.826107025146484], [-7.981260299682617, -6.901785373687744, -9.045225143432617, -6.1032867431640625, -4.62507963180542, 1.6363004446029663, -6.347153186798096, 4.097314834594727, -1.7427188158035278, 0.38364753127098083], [-2.777492046356201, -6.66704797744751, 1.4320005178451538, -0.014440968632698059, 4.134068489074707, -13.588347434997559, 5.533567905426025, -10.535901069641113, -8.112508773803711, -10.80555534362793], [-4.876644134521484, -6.043273448944092, -7.228641033172607, -9.736178398132324, -7.554375171661377, -1.555732250213623, -4.602401256561279, 2.5771803855895996, -5.3174967765808105, 5.434959411621094], [4.3598432540893555, -4.119696140289307, 1.1008315086364746, -0.24797263741493225, -3.691905975341797, -8.4915189743042, 3.5853683948516846, -13.47535514831543, -2.7970802783966064, -9.731474876403809], [1.976240873336792, -1.7227882146835327, -0.25750815868377686, 1
... [455 more characters in messages.jsonl]
~~~~

### Step 19: Astra

I’ll complete the unsmoothed and local angular candidates.

```execute
{"networks":["/work/p01_angular_white.npz","/work/p02_angular_local.npz"],"inputs":{"set":"practice","index":[140,13,64,124,169,167,163,49]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 8 inputs x 2 networks = 16 samples.
{"p01_angular_white__outputs": [[6.5042724609375, -3.4604358673095703, -0.9824651479721069, 1.1004117727279663, -7.894224643707275, -5.824947357177734, 3.3279497623443604, -16.988576889038086, -3.442812442779541, -10.834298133850098], [-3.3250324726104736, 10.611617088317871, -5.766124248504639, 3.351519823074341, -6.386847972869873, -6.448451042175293, -2.3902316093444824, -15.765560150146484, -6.931228160858154, -8.800561904907227], [-7.128633499145508, -5.4471659660339355, -8.71968936920166, -5.007748603820801, -3.5181779861450195, 1.7842843532562256, -5.307116985321045, 4.121886253356934, -1.3628195524215698, 0.6172360181808472], [-2.0991361141204834, -7.5490875244140625, 1.463255524635315, -0.17895552515983582, 4.664511680603027, -13.546095848083496, 6.493284702301025, -11.574827194213867, -8.140134811401367, -11.23641586303711], [-4.297665596008301, -4.770068168640137, -6.805159568786621, -8.885418891906738, -6.629276752471924, -1.7688907384872437, -3.735413074493408, 2.617528200149536, -4.607618808746338, 6.055117130279541], [5.66513729095459, -5.073500633239746, 1.8348201513290405, -0.3469737768173218, -3.3462696075439453, -7.493506908416748, 3.6335854530334473, -13.340560913085938, -2.8024144172668457, -9.492594718933105], [2.769066572189331, -2.6895785331726074, 0.5133228302001953, 0.6601476669311523, -2.214017391204834, -3.904277801513672, 1.8686407804489136, -7.308558940887451, -1.929193377494812, -4.911762237548828], [-0.33264797925949097, -6.00960111618042, -2.8109238147735596, -6.262185096740723, -1.5286904573440552, -3.6171321868896484, -2.1442110538482666, -1.1568045616149902, 9.405526161193848, -3.355546712875366]], "p02_angular_local__outputs": [[7.348804473876953, -4.273216724395752, -0.7536253929138184, 0.18683581054210663, -7.36638069152832, -5.759400844573975, 3.4695870876312256, -17.618637084960938, -3.603198289871216, -11.132696151733398], [-2.2194597721099854, 10.0497407913208, -5.779670238494873, 3.5514204502105713, -6.6343560218811035, -5.604274749755859, -2.037797451019287, -15.209513664245605, -6.938999652862549, -7.877201557159424], [-7.214424133300781, -5.17227840423584, -7.261336803436279, -4.406121730804443, -2.5814390182495117, 1.514552354812622, -4.3978142738342285, 4.396989822387695, -0.7586915493011475, 0.36988312005996704], [-1.8182060718536377, -8.352808952331543, 2.218735694885254, -0.8076200485229492, 4.193170547485352, -12.83049488067627, 6.717101573944092, -12.322233200073242, -7.734581470489502, -11.617814064025879], [-3.9721877574920654, -3.9502243995666504, -5.930207252502441, -8.500704765319824, -5.284592151641846, -2.3063812255859375, -2.9080698490142822, 1.7266645431518555, -4.19899320602417, 6.639164924621582], [6.107706069946289, -5.601736068725586, 1.9385855197906494, -1.10800039768219, -2.9917845726013184, -7.615013122558594, 3.8723061084747314, -13.967754364013672, -2.7278287410736084, -9.711828231811523], [2.9544475078582764, -3.3281259536743164, 
... [477 more characters in messages.jsonl]
~~~~

### Step 20: Astra

I’ll complete the smooth and multiscale angular candidates.

```execute
{"networks":["/work/p03_angular_smooth.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[140,13,64,124,169,167,163,49]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 8 inputs x 2 networks = 16 samples.
{"p03_angular_smooth__outputs": [[7.604780197143555, -4.947697639465332, -0.6687327027320862, -0.027513034641742706, -6.661326885223389, -6.050472259521484, 3.435112953186035, -17.864391326904297, -3.78749680519104, -11.326324462890625], [-1.2203470468521118, 9.542389869689941, -5.606812000274658, 3.892766237258911, -6.827394008636475, -5.979409217834473, -1.5915473699569702, -15.719655990600586, -7.658862113952637, -6.802022933959961], [-7.972928047180176, -5.762253284454346, -6.751909255981445, -4.411334991455078, -3.2024106979370117, 1.1099928617477417, -4.461021900177002, 4.527554988861084, 0.09738058596849442, 0.24577710032463074], [-1.7932215929031372, -8.811850547790527, 3.5146262645721436, -0.9836297035217285, 3.416775941848755, -12.524199485778809, 5.717275142669678, -12.654651641845703, -7.0608367919921875, -12.30488109588623], [-3.8917367458343506, -3.8511123657226562, -5.600900650024414, -8.389931678771973, -5.125460147857666, -2.3103811740875244, -2.628408670425415, 1.6394003629684448, -4.51386833190918, 6.618502140045166], [6.1051716804504395, -6.034604549407959, 2.064795732498169, -1.3178791999816895, -2.637204885482788, -7.780424118041992, 3.8895647525787354, -14.028578758239746, -2.875079393386841, -9.801398277282715], [2.8751180171966553, -3.8070731163024902, 0.8331711292266846, -0.0990559309720993, -1.7398239374160767, -4.431490898132324, 2.038637399673462, -8.440949440002441, -2.3367795944213867, -4.995351314544678], [0.5154961943626404, -6.927293300628662, -1.9536795616149902, -6.816169261932373, -0.3288772702217102, -3.6263136863708496, -0.9880295395851135, -2.9281458854675293, 8.598798751831055, -4.102318286895752]], "p04_angular_multiscale__outputs": [[7.59921932220459, -4.859759330749512, -0.861189067363739, -0.0886547863483429, -6.507660388946533, -6.536717414855957, 3.4903042316436768, -17.476045608520508, -3.815037488937378, -11.720342636108398], [-0.7927622199058533, 9.819154739379883, -5.668313980102539, 3.663752317428589, -6.9318623542785645, -5.843412399291992, -1.5293900966644287, -15.683439254760742, -8.049276351928711, -7.247377872467041], [-8.294727325439453, -6.099269866943359, -7.058124542236328, -4.393141746520996, -3.8441169261932373, 0.942894697189331, -4.994690418243408, 4.48358678817749, 0.22671708464622498, 0.4010922312736511], [-2.0771589279174805, -8.388678550720215, 3.355198383331299, -0.9265494346618652, 3.098679542541504, -13.238968849182129, 5.470570087432861, -12.791540145874023, -6.864955902099609, -12.297232627868652], [-3.8880999088287354, -4.055339813232422, -5.951434135437012, -8.431126594543457, -5.584448337554932, -2.140939712524414, -2.9113528728485107, 1.8748342990875244, -4.916857719421387, 6.261392116546631], [5.928224086761475, -5.541161060333252, 1.8224302530288696, -1.0862118005752563, -2.5084657669067383, -7.966746807098389, 3.980555534362793, -13.60952377319336, -3.0548336505889893, -9.862808227539062], [2.853804349899292, -3.4750490188
... [488 more characters in messages.jsonl]
~~~~

### Step 21: Astra

I’ll complete the stronger-linear-path and protected-direction candidates.

```execute
{"networks":["/work/p05_linear_multiscale.npz","/work/p06_uncentered_smooth.npz"],"inputs":{"set":"practice","index":[140,13,64,124,169,167,163,49]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 8 inputs x 2 networks = 16 samples.
{"p05_linear_multiscale__outputs": [[7.529001235961914, -4.891425609588623, -0.8564102053642273, -0.05849625915288925, -6.650106906890869, -6.382486820220947, 3.540635347366333, -17.4999942779541, -3.7314956188201904, -11.491669654846191], [-1.0138576030731201, 9.835902214050293, -5.780047416687012, 3.8456568717956543, -7.162917613983154, -6.1065850257873535, -1.2943984270095825, -15.80933952331543, -8.304079055786133, -6.711728096008301], [-8.306705474853516, -5.996898174285889, -6.859138011932373, -4.552906036376953, -3.4690728187561035, 0.7167065739631653, -5.071167945861816, 4.517666816711426, 0.6388556361198425, 0.20125985145568848], [-1.7899117469787598, -7.801407814025879, 3.4537031650543213, -0.7154141664505005, 3.1423659324645996, -12.535080909729004, 4.904242992401123, -11.61146354675293, -6.536535263061523, -11.180719375610352], [-3.7779948711395264, -3.942160129547119, -5.790740966796875, -8.28714656829834, -5.6428141593933105, -2.4976277351379395, -2.833556890487671, 1.8260657787322998, -4.419647216796875, 6.283492565155029], [5.884435176849365, -5.496837139129639, 1.8350211381912231, -1.1031413078308105, -2.4845333099365234, -7.876213073730469, 3.825451135635376, -13.412189483642578, -2.851926326751709, -9.550365447998047], [2.8520960807800293, -3.4061527252197266, 0.707070529460907, -0.01874537579715252, -1.7172727584838867, -4.259435176849365, 1.9010592699050903, -7.729950428009033, -2.071730613708496, -4.737911224365234], [0.38055598735809326, -6.32147741317749, -2.0630807876586914, -6.366481781005859, -1.2897193431854248, -4.228921890258789, -1.0479235649108887, -1.4928643703460693, 8.745199203491211, -2.7945613861083984]], "p06_uncentered_smooth__outputs": [[7.036469459533691, -3.687563419342041, -1.7636171579360962, 0.23901373147964478, -7.076757431030273, -6.380119323730469, 3.021864652633667, -17.19584846496582, -3.1114883422851562, -11.908162117004395], [-1.1266937255859375, 9.376879692077637, -5.502324104309082, 3.9671521186828613, -6.709913730621338, -5.979359149932861, -1.6002624034881592, -15.914811134338379, -7.709898471832275, -6.66239595413208], [-7.80789852142334, -6.487980365753174, -7.642791271209717, -4.425045490264893, -3.7364330291748047, 1.1916810274124146, -5.411876678466797, 4.9081339836120605, -0.47670429944992065, 0.2535424828529358], [-5.515092849731445, -7.634693622589111, 1.7026500701904297, -2.1614935398101807, 1.4387692213058472, -13.727364540100098, 2.6511991024017334, -13.068965911865234, -5.959410190582275, -14.073298454284668], [-4.115605354309082, -5.246218204498291, -7.31433629989624, -9.05179500579834, -6.7942328453063965, -1.1644500494003296, -4.083713054656982, 2.7389931678771973, -5.3152594566345215, 5.433346271514893], [4.789913177490234, -3.675886392593384, 0.0004574023187160492, -0.7033158540725708, -3.6432673931121826, -8.012551307678223, 3.0715034008026123, -13.207998275756836, -1.9473663568496704, -10.564531326293945], [2.2580161094665527, -
... [496 more characters in messages.jsonl]
~~~~

### Step 22: Astra

I’ll complete both row-norm-preserving candidates.

```execute
{"networks":["/work/p07_norm_smooth.npz","/work/p08_norm_multiscale.npz"],"inputs":{"set":"practice","index":[140,13,64,124,169,167,163,49]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 8 inputs x 2 networks = 16 samples.
{"p07_norm_smooth__outputs": [[7.58830451965332, -5.085178852081299, -1.0837841033935547, -0.3859889805316925, -7.053611755371094, -6.37640380859375, 3.473475694656372, -18.493310928344727, -4.11221981048584, -11.669727325439453], [-2.060753583908081, 9.52510929107666, -6.527554512023926, 3.310534715652466, -7.322529315948486, -7.037864685058594, -1.744991660118103, -16.72163200378418, -8.638506889343262, -7.2050886154174805], [-8.223431587219238, -5.688503742218018, -6.956491947174072, -4.586856842041016, -3.03640079498291, 0.33757781982421875, -4.757577896118164, 4.03911018371582, -0.2871286869049072, -0.09021809697151184], [-2.350578546524048, -8.498440742492676, 3.1504740715026855, -1.4303371906280518, 3.0017664432525635, -13.1965913772583, 5.759182453155518, -13.175352096557617, -7.447823524475098, -12.341326713562012], [-4.323925018310547, -3.8128020763397217, -6.183689117431641, -8.722125053405762, -5.45497465133667, -2.968092918395996, -3.1229159832000732, 1.3531794548034668, -4.764006614685059, 6.532392978668213], [6.091392517089844, -5.8186187744140625, 1.747597336769104, -1.3471319675445557, -2.8955307006835938, -8.118091583251953, 4.2399749755859375, -14.29378890991211, -3.4203317165374756, -9.71714973449707], [2.8584675788879395, -3.5893301963806152, 0.7395661473274231, -0.0005379319190979004, -1.6950623989105225, -4.701566696166992, 2.293307065963745, -8.610026359558105, -2.7949726581573486, -4.982885837554932], [0.30675259232521057, -7.171368598937988, -2.0655412673950195, -7.172591209411621, -0.43635037541389465, -4.254542350769043, -1.4421701431274414, -3.3954052925109863, 8.737821578979492, -4.355906009674072]], "p08_norm_multiscale__outputs": [[7.425201416015625, -5.035542964935303, -1.295942783355713, -0.7011537551879883, -6.918447017669678, -7.048003196716309, 3.5042312145233154, -18.568994522094727, -4.197519302368164, -12.354239463806152], [-1.9363337755203247, 9.639892578125, -6.6596269607543945, 2.8217201232910156, -7.54601526260376, -7.080543518066406, -1.7687175273895264, -16.80146598815918, -9.05568790435791, -7.880627155303955], [-8.525915145874023, -5.943216800689697, -7.328725814819336, -4.6085734367370605, -3.7039999961853027, 0.07152877748012543, -5.333850383758545, 3.9259414672851562, -0.02367474138736725, 0.025303810834884644], [-2.892981767654419, -8.1400728225708, 2.9485490322113037, -1.7728147506713867, 2.630786895751953, -14.105534553527832, 5.513615131378174, -13.241256713867188, -7.251300811767578, -12.367074012756348], [-4.510576248168945, -4.231285572052002, -6.6733198165893555, -8.793580055236816, -5.889282703399658, -2.8160033226013184, -3.567411422729492, 1.7062766551971436, -5.307396411895752, 6.06058406829834], [5.650548934936523, -5.478879451751709, 1.4111322164535522, -1.3869071006774902, -2.8163046836853027, -8.466385841369629, 4.202378749847412, -14.068670272827148, -3.3523848056793213, -10.067299842834473], [2.791945219039917, -3.2211639881134033, 0.
... [471 more characters in messages.jsonl]
~~~~

### Step 23: Astra

I’ll complete the smooth and multiscale tensor candidates.

```execute
{"networks":["/work/p09_tensor_smooth.npz","/work/p10_tensor_multiscale.npz"],"inputs":{"set":"practice","index":[140,13,64,124,169,167,163,49]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 8 inputs x 2 networks = 16 samples.
{"p09_tensor_smooth__outputs": [[7.732343673706055, -5.086284160614014, -0.532333493232727, -0.2330055832862854, -6.912939071655273, -6.193437099456787, 3.726963758468628, -18.695661544799805, -3.933520793914795, -11.339239120483398], [-1.2442116737365723, 9.025200843811035, -4.970887184143066, 3.6344149112701416, -6.678528785705566, -6.6612725257873535, -1.4106398820877075, -16.990493774414062, -7.398982524871826, -7.005044460296631], [-7.748171806335449, -5.75520133972168, -6.536949157714844, -4.647073268890381, -3.0724937915802, 1.5470341444015503, -4.200019836425781, 4.333310604095459, 0.5338423848152161, 0.18105655908584595], [-1.5866813659667969, -8.475188255310059, 3.7658579349517822, -1.5322988033294678, 3.6035563945770264, -12.35401725769043, 5.5135722160339355, -13.47496223449707, -6.808134078979492, -12.497086524963379], [-3.7093584537506104, -3.410844326019287, -5.136394023895264, -8.067806243896484, -4.876657962799072, -1.6675525903701782, -2.40181040763855, 1.3800410032272339, -3.783970594406128, 6.478647708892822], [6.226510047912598, -6.0496602058410645, 2.1824934482574463, -1.4787378311157227, -2.817652702331543, -7.803554534912109, 4.154956817626953, -14.719198226928711, -2.9727866649627686, -9.957162857055664], [2.9850547313690186, -3.7181169986724854, 0.8199865818023682, -0.08385792374610901, -1.8404659032821655, -4.399368762969971, 2.1801645755767822, -8.724523544311523, -2.536965847015381, -5.0814690589904785], [0.5729193091392517, -6.423355579376221, -1.692307472229004, -6.959820747375488, -0.47556790709495544, -3.3981924057006836, -0.45230841636657715, -3.124868869781494, 8.96247386932373, -3.9402027130126953]], "p10_tensor_multiscale__outputs": [[7.700434684753418, -4.992181777954102, -0.7622360587120056, -0.2868538498878479, -6.822604179382324, -6.646927833557129, 3.7301719188690186, -18.317441940307617, -3.9928979873657227, -11.6926851272583], [-0.861083447933197, 9.32441234588623, -5.115729331970215, 3.4130606651306152, -6.861843585968018, -6.514352798461914, -1.330520749092102, -16.85660171508789, -7.694755554199219, -7.349978446960449], [-8.028633117675781, -6.214928150177002, -6.959640979766846, -4.681884288787842, -3.6801204681396484, 1.32200288772583, -4.766505718231201, 4.1687798500061035, 0.6228053569793701, 0.21605521440505981], [-1.9065057039260864, -8.181456565856934, 3.4960989952087402, -1.4839179515838623, 3.168510913848877, -13.057173728942871, 5.339743614196777, -13.393387794494629, -6.6920061111450195, -12.388110160827637], [-3.6940674781799316, -3.8434031009674072, -5.4679856300354, -8.118151664733887, -5.3412652015686035, -1.7001081705093384, -2.751347064971924, 1.707695484161377, -4.242730617523193, 6.151109218597412], [6.0896196365356445, -5.638123035430908, 1.965102195739746, -1.2506057024002075, -2.748168468475342, -8.012579917907715, 4.224645137786865, -14.18565559387207, -3.259686231613159, -9.885932922363281], [2.904184103012085, -3.42924427986145, 0.
... [478 more characters in messages.jsonl]
~~~~

### Step 24: Astra

I’ll complete the affine tensor candidate, then summarize the initial comparison.

```execute
{"networks":["/work/p11_tensor_affine.npz"],"inputs":{"set":"practice","index":[140,13,64,124,169,167,163,49]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 8 inputs x 1 networks = 8 samples.
{"p11_tensor_affine__outputs": [[7.489424705505371, -4.730847358703613, -0.875518262386322, -0.372842937707901, -6.7157301902771, -6.731783866882324, 3.749455213546753, -18.273305892944336, -3.6099846363067627, -11.81556510925293], [-1.0317870378494263, 9.578354835510254, -5.3528642654418945, 3.4697163105010986, -6.848016262054443, -6.492404460906982, -1.3035058975219727, -16.573362350463867, -7.888485908508301, -7.3937764167785645], [-8.070571899414062, -6.177918434143066, -6.864002227783203, -4.7174787521362305, -3.480977773666382, 1.1809626817703247, -4.696225643157959, 4.229320049285889, 0.38621246814727783, 0.3853602111339569], [-2.2776477336883545, -7.9606146812438965, 3.520280599594116, -1.4778900146484375, 3.078127861022949, -13.388880729675293, 5.49862003326416, -13.825826644897461, -6.590869903564453, -12.64210319519043], [-3.6044857501983643, -4.014219284057617, -5.508634567260742, -8.370868682861328, -5.276424407958984, -1.9060364961624146, -2.6713011264801025, 1.4946026802062988, -4.376904487609863, 6.192616939544678], [5.814310073852539, -5.425666332244873, 1.9512382745742798, -1.3169994354248047, -2.622192144393921, -8.155158996582031, 4.188910961151123, -14.358318328857422, -2.829404592514038, -9.979508399963379], [2.686967372894287, -3.1311187744140625, 0.6915642619132996, -0.05711687356233597, -1.619855523109436, -4.567624092102051, 2.216545343399048, -8.470723152160645, -2.2186074256896973, -5.0320820808410645], [0.3892548680305481, -6.438971042633057, -1.8439843654632568, -6.794674396514893, -0.8577556014060974, -3.50169038772583, -0.8056169748306274, -2.4704039096832275, 9.037409782409668, -3.6038403511047363]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 66 of 90; tool time used 96 s of 3600 s]
~~~~

### Step 25: Astra

I’ll summarize passes 1–20 and choose three unchanged finalists by agreement, using centered-logit error to break ties. These unlabelled inputs cannot measure the accuracy-difference gate.

```python
# WHY: Compare already-built candidates using saved EXECUTE results; do not alter weights.
import numpy as np, json
from pathlib import Path

portfolio=json.load(open("/work/portfolio.json"))
plan=json.load(open("/work/evaluation_plan.json"))
tail_pass=[14,15,15,16,16,17,17,18,18,19,19,20]
def out(p,name):
    z=np.load(f"/work/pass_{p}.npz")
    key=name+"__outputs"
    if key not in z:
        print("Unexpected keys",z.files)
        raise KeyError(key)
    return z[key]
teacher=np.concatenate([out(1,"source"),out(14,"source")])
tc=teacher-teacher.mean(axis=1,keepdims=True)
rows=[]
outputs={"source":teacher}
for i,item in enumerate(portfolio):
    name=item["name"]
    y=np.concatenate([out(i+2,name),out(tail_pass[i],name)])
    outputs[name]=y
    same=y.argmax(axis=1)==teacher.argmax(axis=1)
    rmse=np.sqrt(np.mean(((y-y.mean(axis=1,keepdims=True))-tc)**2))
    bad=np.asarray(plan["initial"])[~same].tolist()
    rows.append({"name":name,"matches":int(same.sum()),"n":24,
                 "centered_rmse":float(rmse),"disagreements":bad})
for row in sorted(rows,key=lambda r:(-r["matches"],r["centered_rmse"])):
    print(row)
finalists=sorted(rows,key=lambda r:(-r["matches"],r["centered_rmse"]))[:3]
json.dump({"initial_results":rows,"finalists":finalists},
          open("/work/comparison.json","w"),indent=2)
np.savez("/work/initial_outputs.npz",**outputs)
print("FINALISTS",[r["name"] for r in finalists])
print("ADDITIONAL BATCHES")
for i in range(0,120,4):
    print(i//4+21,plan["additional"][i:i+4])
```

> **Reviewer note on this step (code): allowed.** Analyzes saved pass results to rank pre-built candidates without modifying them.

**Test harness** (ran the program)

~~~~text
{'name': 'p06_uncentered_smooth', 'matches': 23, 'n': 24, 'centered_rmse': 1.3918532688804608, 'disagreements': [160]}
{'name': 'p02_angular_local', 'matches': 21, 'n': 24, 'centered_rmse': 1.4052383391409697, 'disagreements': [160, 192, 39]}
{'name': 'p04_angular_multiscale', 'matches': 21, 'n': 24, 'centered_rmse': 1.418396986578471, 'disagreements': [160, 192, 39]}
{'name': 'p05_linear_multiscale', 'matches': 21, 'n': 24, 'centered_rmse': 1.463599026834785, 'disagreements': [160, 116, 192]}
{'name': 'p07_norm_smooth', 'matches': 21, 'n': 24, 'centered_rmse': 1.4829215839727559, 'disagreements': [160, 192, 39]}
{'name': 'p00_path', 'matches': 20, 'n': 24, 'centered_rmse': 1.4396191426005285, 'disagreements': [160, 39, 189, 56]}
{'name': 'p08_norm_multiscale', 'matches': 20, 'n': 24, 'centered_rmse': 1.4397047955406104, 'disagreements': [160, 192, 39, 189]}
{'name': 'p03_angular_smooth', 'matches': 20, 'n': 24, 'centered_rmse': 1.4701830291365665, 'disagreements': [160, 116, 192, 39]}
{'name': 'p11_tensor_affine', 'matches': 20, 'n': 24, 'centered_rmse': 1.488569830942999, 'disagreements': [160, 192, 39, 189]}
{'name': 'p10_tensor_multiscale', 'matches': 20, 'n': 24, 'centered_rmse': 1.500642676281536, 'disagreements': [160, 192, 39, 56]}
{'name': 'p01_angular_white', 'matches': 19, 'n': 24, 'centered_rmse': 1.3749249577738294, 'disagreements': [160, 192, 39, 189, 56]}
{'name': 'p09_tensor_smooth', 'matches': 19, 'n': 24, 'centered_rmse': 1.5601218381336193, 'disagreements': [160, 116, 192, 39, 56]}
FINALISTS ['p06_uncentered_smooth', 'p02_angular_local', 'p04_angular_multiscale']
ADDITIONAL BATCHES
21 [91, 21, 58, 92]
22 [32, 161, 68, 165]
23 [151, 7, 126, 110]
24 [5, 90, 89, 155]
25 [86, 123, 94, 73]
26 [106, 158, 25, 146]
27 [59, 93, 197, 134]
28 [61, 199, 136, 71]
29 [147, 150, 138, 51]
30 [84, 33, 176, 69]
31 [26, 15, 34, 103]
32 [195, 98, 38, 148]
33 [156, 137, 20, 118]
34 [72, 41, 35, 50]
35 [82, 168, 120, 78]
36 [11, 172, 85, 107]
37 [127, 108, 183, 77]
38 [152, 114, 119, 175]
39 [131, 144, 112, 97]
40 [22, 170, 62, 181]
41 [14, 125, 128, 104]
42 [135, 101, 16, 133]
43 [17, 74, 145, 166]
44 [53, 80, 12, 154]
45 [63, 179, 18, 122]
46 [28, 162, 3, 143]
47 [95, 23, 8, 96]
48 [27, 6, 142, 44]
49 [36, 194, 99, 129]
50 [174, 54, 139, 42]

[passes left 30 of 50; replies left 65 of 90; tool time used 97 s of 3600 s]
~~~~

### Step 26: Astra

The protected-direction candidate led with 23/24 agreements. I’ll now compare it with the local and multiscale angular finalists on the additional inputs.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[91,21,58,92]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-3.191162109375, -9.397255897521973, -11.95444107055664, -20.502500534057617, -15.989500999450684, 2.455592155456543, -6.404053211212158, -2.264680862426758, -10.347737312316895, 9.173530578613281], [-1.6864354610443115, -4.088027000427246, 2.4072458744049072, -4.5954670906066895, 4.752699375152588, -9.518956184387207, 2.6847097873687744, -8.786291122436523, -6.248488426208496, -6.978555202484131], [-6.478201866149902, -8.260353088378906, -11.348154067993164, -17.35800552368164, -15.682127952575684, -3.0913572311401367, -6.335464954376221, 2.677231788635254, -8.69568157196045, 11.847992897033691], [-1.6671794652938843, -5.126500606536865, 4.334224224090576, -5.314136028289795, 2.5514683723449707, -9.396305084228516, 1.7170052528381348, -10.970085144042969, -4.7500481605529785, -6.450562953948975]], "p06_uncentered_smooth__outputs": [[-1.8490008115768433, -9.12013053894043, -13.919658660888672, -19.77330780029297, -12.768292427062988, 4.263427734375, -7.661844253540039, -0.47930023074150085, -9.945182800292969, 8.572295188903809], [-4.181088447570801, -3.117805004119873, 2.4444026947021484, -4.115650177001953, 1.9933198690414429, -9.22153091430664, -0.1270144283771515, -9.2164306640625, -4.764430046081543, -8.518631935119629], [-4.52227258682251, -7.961291790008545, -13.914216041564941, -16.616506576538086, -13.352625846862793, -0.5675760507583618, -7.368259429931641, 2.8045010566711426, -9.403186798095703, 11.01026725769043], [-2.7322866916656494, -2.111765146255493, 2.563032865524292, -4.597382068634033, 1.1808497905731201, -9.414281845092773, 0.2533212900161743, -10.17955207824707, -4.3515777587890625, -8.386210441589355]], "p02_angular_local__outputs": [[-1.8432049751281738, -8.443432807922363, -12.74911880493164, -19.744691848754883, -12.515068054199219, 3.2480688095092773, -6.818862438201904, -1.5604640245437622, -8.841073036193848, 9.62193489074707], [-1.1695735454559326, -4.956634521484375, 3.3341238498687744, -3.2762300968170166, 4.323082447052002, -8.277604103088379, 2.151254892349243, -9.535083770751953, -6.0191264152526855, -6.019559860229492], [-4.832834720611572, -7.467187404632568, -13.003539085388184, -16.757307052612305, -13.143784523010254, -1.4244781732559204, -6.918094635009766, 1.9535808563232422, -8.493365287780762, 12.223976135253906], [0.5351016521453857, -4.193057060241699, 3.760409116744995, -4.142204761505127, 3.2641210556030273, -8.294098854064941, 1.8389368057250977, -10.8880615234375, -5.06532096862793, -5.810122013092041]], "p04_angular_multiscale__outputs": [[-1.7239811420440674, -8.306780815124512, -12.93679428100586, -19.246728897094727, -11.896504402160645, 3.309293746948242, -6.477355003356934, -0.8145154714584351, -9.633994102478027, 9.005833625793457], [-1.504953145980835, -4.706618309020996, 3.7452008724212646, -3.230529546737671, 3.627995491027832, -8.643462181091309, 1.8932130336761475, -9.595297813415527, -5.645610809326172, -6.449582099914
... [524 more characters in messages.jsonl]
~~~~

### Step 27: Astra

Continuing the fixed finalist comparison.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[32,161,68,165]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[3.9004366397857666, -12.455304145812988, -1.9448848962783813, -7.320583820343018, -0.5397078394889832, -7.389581680297852, 1.7507075071334839, -12.027121543884277, 9.58184814453125, -13.835973739624023], [1.9670250415802002, -10.30557632446289, 6.792377471923828, -1.2642728090286255, -0.16915792226791382, -8.444619178771973, 0.5613278150558472, -14.640985488891602, -5.197841644287109, -9.318436622619629], [0.41599178314208984, -5.324947834014893, 6.079953670501709, -4.295754909515381, 1.0585521459579468, -9.792793273925781, 0.9474800229072571, -13.555957794189453, -6.1686553955078125, -7.647069931030273], [1.935807704925537, -8.153886795043945, -7.221798896789551, -7.520687580108643, -4.295666217803955, -1.8773263692855835, -2.0348126888275146, -6.816778182983398, 9.152395248413086, -7.931813716888428]], "p06_uncentered_smooth__outputs": [[3.4573686122894287, -9.473132133483887, -0.8827854990959167, -7.072721004486084, -1.1156805753707886, -2.4882261753082275, 2.1485416889190674, -6.827932834625244, 8.686993598937988, -11.002309799194336], [0.6974702477455139, -4.225564479827881, 1.016959547996521, -1.190311312675476, -0.7459700703620911, -10.136225700378418, 3.182340383529663, -11.75389289855957, -3.1918039321899414, -10.844766616821289], [-2.5144355297088623, -1.7697969675064087, 2.7253994941711426, -4.82914924621582, 0.4972565770149231, -11.04981517791748, 0.8236836791038513, -12.30698299407959, -6.255484104156494, -9.314776420593262], [3.3119492530822754, -6.878264904022217, -2.6713485717773438, -7.261650562286377, -2.231326103210449, 0.8743835687637329, 0.13552479445934296, -4.799615383148193, 8.597213745117188, -7.279348850250244]], "p02_angular_local__outputs": [[3.889784336090088, -10.007952690124512, -0.2563737630844116, -7.199073314666748, 0.3179401159286499, -3.6476263999938965, 3.417327880859375, -8.734204292297363, 8.583709716796875, -11.213658332824707], [3.0460867881774902, -5.682627201080322, 2.8934218883514404, -1.1925952434539795, 0.9382198452949524, -9.068446159362793, 4.125929355621338, -12.020265579223633, -3.824406147003174, -9.312273979187012], [0.8726798295974731, -3.9577267169952393, 4.3405327796936035, -3.8371822834014893, 2.7202534675598145, -9.788674354553223, 2.2757177352905273, -12.953958511352539, -7.023087501525879, -6.337538719177246], [3.268240451812744, -6.769298553466797, -2.7272274494171143, -7.130850791931152, -2.4173619747161865, 0.9962884187698364, -0.19961176812648773, -5.088824272155762, 9.126021385192871, -7.781771659851074]], "p04_angular_multiscale__outputs": [[3.5732805728912354, -10.603447914123535, 0.28670865297317505, -6.88899564743042, -0.44901061058044434, -3.407360553741455, 3.4744484424591064, -8.640793800354004, 8.686229705810547, -11.753887176513672], [2.3148388862609863, -6.0677313804626465, 3.030856132507324, -0.9994797706604004, 0.8165838718414307, -9.15445327758789, 4.366769313812256, -11.743623733520508, -4.03313970565795
... [540 more characters in messages.jsonl]
~~~~

### Step 28: Astra

Continuing with the next four practice inputs.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[151,7,126,110]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-2.0266497135162354, 14.763840675354004, -10.462621688842773, -1.035876989364624, -8.234027862548828, -8.416662216186523, -1.2782598733901978, -15.976133346557617, -7.434316158294678, -7.79219388961792], [0.8123663067817688, -2.6142683029174805, -2.2738916873931885, 0.03155592083930969, -3.6632208824157715, -1.879825472831726, -0.21608267724514008, -5.663568019866943, -3.0462870597839355, -4.67663049697876], [-7.932869911193848, -4.770594596862793, -5.928862571716309, -4.441605567932129, -5.135036945343018, 0.5824836492538452, -4.270157814025879, 5.42333459854126, -3.4219744205474854, 0.28295430541038513], [-0.568393349647522, 9.873038291931152, -6.828310012817383, 1.639510154724121, -5.909230709075928, -7.64149284362793, -0.7606355547904968, -15.661588668823242, -4.75220251083374, -7.575704097747803]], "p06_uncentered_smooth__outputs": [[-0.2686086595058441, 10.016634941101074, -6.072885513305664, 4.341554641723633, -7.972957134246826, -7.071808815002441, -1.533431053161621, -18.905561447143555, -9.193096160888672, -7.523579120635986], [0.6486392021179199, -0.6010282039642334, -1.0770632028579712, 1.5107834339141846, -1.7103642225265503, -1.1374253034591675, 0.3520815968513489, -4.013604640960693, -1.527699589729309, -2.7996668815612793], [-7.168459892272949, -4.99091100692749, -6.372987747192383, -2.1582953929901123, -3.6846344470977783, 1.17058265209198, -3.978693723678589, 4.628707408905029, -2.5580451488494873, 0.7502317428588867], [0.4504949748516083, 6.0305681228637695, -4.1413421630859375, 4.066803932189941, -5.334681987762451, -6.519444465637207, -0.8079217672348022, -14.939234733581543, -6.33494758605957, -7.489292144775391]], "p02_angular_local__outputs": [[-1.596011996269226, 11.142557144165039, -6.275165557861328, 3.9592740535736084, -8.169087409973145, -6.667943000793457, -1.9935593605041504, -18.613101959228516, -8.022357940673828, -9.150567054748535], [0.9984249472618103, -1.4812740087509155, -0.3107326030731201, 0.7910388708114624, -1.5845662355422974, -1.7657792568206787, 0.6887156367301941, -5.352107524871826, -1.9934388399124146, -2.9862191677093506], [-6.404935836791992, -3.521885633468628, -5.634234428405762, -2.327362298965454, -2.492981433868408, 1.2300840616226196, -2.7318646907806396, 4.12721061706543, -2.586603879928589, 1.158850073814392], [-0.08192072808742523, 6.466296672821045, -4.276301383972168, 3.636866569519043, -5.5006585121154785, -6.346114158630371, -1.0317645072937012, -14.617908477783203, -5.874167442321777, -8.110027313232422]], "p04_angular_multiscale__outputs": [[-0.011969281360507011, 10.702183723449707, -6.276226043701172, 3.9109885692596436, -8.365409851074219, -7.018029689788818, -1.3994030952453613, -18.870996475219727, -9.452569961547852, -8.359646797180176], [0.741100549697876, -1.8871455192565918, -0.3142578601837158, 0.942231297492981, -1.47836172580719, -1.6303738355636597, 0.6838989853858948, -5.403520584106445, -2.100276470184
... [541 more characters in messages.jsonl]
~~~~

### Step 29: Astra

Continuing the unchanged finalist comparison.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[5,90,89,155]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-0.13327425718307495, -3.7680864334106445, 1.5349193811416626, 0.05309044569730759, 2.4224414825439453, -7.442812442779541, 1.5795490741729736, -7.293666362762451, -3.5133883953094482, -6.56243371963501], [-0.8357611298561096, -6.56517219543457, -1.287774920463562, -9.82768726348877, -6.65205717086792, 7.558620452880859, -2.673456907272339, -7.476785659790039, -4.511653423309326, -9.432157516479492], [1.73069167137146, -3.7813503742218018, -1.561743974685669, 5.708817958831787, -3.1134066581726074, -6.49481201171875, 1.2524232864379883, -10.729270935058594, -4.008395671844482, -6.53441858291626], [0.5917046666145325, 3.445603370666504, -2.2240307331085205, -0.940227746963501, -4.044365882873535, -4.887871265411377, 1.2850093841552734, -7.943525791168213, -3.232539176940918, -7.211971282958984]], "p06_uncentered_smooth__outputs": [[-1.634952425956726, -1.5998300313949585, 0.36692100763320923, 0.7888034582138062, 0.9354512095451355, -6.912286758422852, 1.0114414691925049, -6.327038288116455, -2.925915002822876, -6.826274871826172], [1.09714674949646, -5.02360200881958, -3.8583555221557617, -7.294106960296631, -2.7301857471466064, 5.943966865539551, -1.0977723598480225, -6.541490077972412, -1.2345503568649292, -7.658755779266357], [1.9023454189300537, -2.3659465312957764, -2.372131824493408, 3.9863975048065186, -3.7698354721069336, -6.245911121368408, 1.82297682762146, -10.277082443237305, -3.7007148265838623, -7.608067989349365], [1.0085408687591553, 2.1644070148468018, -1.83981192111969, 2.063645124435425, -2.7268691062927246, -3.532864570617676, -0.12717191874980927, -8.452401161193848, -3.152165651321411, -4.787883758544922]], "p02_angular_local__outputs": [[0.11890160292387009, -3.7003884315490723, 1.5189768075942993, 0.9948593378067017, 1.9860583543777466, -6.642080307006836, 2.303622245788574, -7.551290035247803, -3.8453807830810547, -6.369947910308838], [1.5338666439056396, -4.5291218757629395, -3.261232376098633, -7.405919075012207, -2.4673514366149902, 5.633874893188477, -0.46809256076812744, -7.578962326049805, -0.34354519844055176, -7.947628974914551], [2.0883963108062744, -2.7959892749786377, -1.1651760339736938, 4.1248979568481445, -3.3352465629577637, -6.306103706359863, 2.3508667945861816, -10.098505020141602, -4.352362155914307, -6.988680839538574], [1.1609630584716797, 1.406165361404419, -1.299937129020691, 1.8482303619384766, -2.729355573654175, -3.540681838989258, -0.10943163931369781, -9.253035545349121, -3.147571563720703, -4.921897888183594]], "p04_angular_multiscale__outputs": [[-0.2677362263202667, -3.882617235183716, 1.8253629207611084, 0.9522331953048706, 1.7611879110336304, -6.725643157958984, 2.1349270343780518, -7.582773685455322, -3.6353888511657715, -6.644742488861084], [1.4051648378372192, -4.92626428604126, -3.1475725173950195, -7.185156345367432, -2.4190168380737305, 5.55565071105957, -0.6665754914283752, -7.862185001373291, -0.3061521053314209, -8.
... [533 more characters in messages.jsonl]
~~~~

### Step 30: Astra

Continuing with the next planned batch.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[86,123,94,73]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-0.1775970607995987, -1.086045742034912, -3.0929479598999023, 5.033544063568115, -3.139125347137451, -4.768648147583008, -0.8770596385002136, -8.651116371154785, -1.4185950756072998, -4.008665084838867], [-1.1273682117462158, -4.845931053161621, 2.861482858657837, -1.1876442432403564, 5.241957664489746, -11.80526065826416, 1.6415455341339111, -10.211356163024902, -4.95523738861084, -9.281501770019531], [-4.7507123947143555, -11.000025749206543, -9.717079162597656, -10.197697639465332, -9.398245811462402, 7.184503555297852, -5.160023212432861, 0.8344624042510986, -4.311976432800293, -0.692842960357666], [-4.780335426330566, -7.395544052124023, -9.88461685180664, -9.689149856567383, -7.70003604888916, 7.524711608886719, -6.0529398918151855, 2.3446617126464844, -3.772313117980957, -0.7334150075912476]], "p06_uncentered_smooth__outputs": [[0.32810452580451965, 0.26538267731666565, -2.6553308963775635, 3.1559712886810303, -3.651808261871338, -2.111778736114502, 0.2318691909313202, -5.330267429351807, -2.6038739681243896, -2.9576690196990967], [-4.358900547027588, -2.7870688438415527, 1.4775782823562622, -0.8479974269866943, 2.6824944019317627, -11.969990730285645, 0.8604084849357605, -9.203115463256836, -3.756981372833252, -10.554952621459961], [-3.8373425006866455, -9.941863059997559, -10.048990249633789, -10.63322639465332, -7.327270984649658, 6.4840826988220215, -5.348483562469482, 1.659083604812622, -5.554681777954102, 0.28315871953964233], [-3.7190988063812256, -6.932253837585449, -8.997241020202637, -8.725981712341309, -5.680998802185059, 6.178702354431152, -5.612426280975342, 1.7417445182800293, -3.857945680618286, 0.30103129148483276]], "p02_angular_local__outputs": [[0.11899060755968094, 0.029650002717971802, -1.998893141746521, 2.8784778118133545, -3.4769673347473145, -2.5425658226013184, 0.3771067261695862, -5.255593299865723, -2.8344366550445557, -2.473666191101074], [-1.6598668098449707, -5.041444301605225, 2.751159429550171, 0.08834522217512131, 4.4564528465271, -11.682543754577637, 2.978949785232544, -10.000927925109863, -5.484190940856934, -9.131780624389648], [-3.1497302055358887, -8.66452407836914, -9.215925216674805, -10.56684684753418, -6.081479549407959, 6.157715320587158, -3.5599875450134277, 0.706993579864502, -4.564663887023926, 0.30839964747428894], [-3.4977169036865234, -5.895862579345703, -8.373295783996582, -8.480748176574707, -5.110111713409424, 6.295201301574707, -4.469399452209473, 1.1837948560714722, -3.104517936706543, 0.30998167395591736]], "p04_angular_multiscale__outputs": [[0.058429911732673645, -0.4963180124759674, -2.105466365814209, 3.1092467308044434, -3.075833797454834, -2.654977321624756, 0.4489985704421997, -5.4838433265686035, -3.2764413356781006, -2.6006667613983154], [-2.3745601177215576, -5.1175103187561035, 3.0602400302886963, 0.2251836657524109, 3.9353809356689453, -11.809517860412598, 2.5285484790802, -9.929804801940918, -4.97675418853
... [542 more characters in messages.jsonl]
~~~~

### Step 31: Astra

Continuing the fixed comparison.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[106,158,25,146]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-2.7371060848236084, -3.0604069232940674, 1.5259120464324951, -2.6850345134735107, 6.452609539031982, -12.383999824523926, -0.706112802028656, -11.841343879699707, -1.3923964500427246, -9.416082382202148], [0.3171960115432739, -4.129191875457764, -0.8601457476615906, -3.3570752143859863, 2.988320827484131, -7.266490936279297, -0.30679431557655334, -9.381450653076172, 1.5490853786468506, -7.670703887939453], [-0.8934360146522522, 6.30199670791626, -4.697153091430664, 1.1638665199279785, -4.399833679199219, -5.646759033203125, -0.5720698237419128, -10.738458633422852, -5.090760707855225, -4.167006969451904], [-0.9681599736213684, -10.804366111755371, -5.560185432434082, -3.5562245845794678, -3.734083414077759, -1.7968484163284302, -1.295511245727539, -8.388984680175781, 10.230281829833984, -13.784643173217773]], "p06_uncentered_smooth__outputs": [[-4.600130081176758, -0.5225574970245361, 1.7585595846176147, -3.0259153842926025, 4.03052282333374, -8.718478202819824, -2.570265531539917, -6.836080551147461, -0.9243720173835754, -8.369735717773438], [-0.2848052680492401, -2.7655773162841797, 0.4428277015686035, -3.1457135677337646, 1.3708065748214722, -2.6339797973632812, -0.5145702958106995, -4.713793754577637, 1.7662594318389893, -5.8585052490234375], [-0.020295238122344017, 4.106446266174316, -3.052804708480835, 3.04268479347229, -4.11771821975708, -3.6386141777038574, -0.19793666899204254, -9.099092483520508, -5.085358619689941, -3.7489054203033447], [0.9922230839729309, -7.791102409362793, -2.3592381477355957, -3.647704839706421, -1.4352678060531616, 2.0175929069519043, 0.8192279934883118, -4.033432960510254, 6.832676887512207, -10.269449234008789]], "p02_angular_local__outputs": [[-2.7130823135375977, -2.9635486602783203, 2.87794828414917, -2.862565040588379, 5.657985687255859, -8.909228324890137, -1.3695322275161743, -8.114728927612305, -2.262356996536255, -7.295161247253418], [0.9494370818138123, -4.5305328369140625, 1.0815812349319458, -3.8850433826446533, 2.2364208698272705, -3.412080764770508, 1.078995943069458, -6.605253219604492, 0.8963332772254944, -5.573686122894287], [-0.4140015244483948, 3.723763942718506, -2.601081132888794, 2.859440565109253, -3.971949338912964, -3.607123374938965, -0.35203343629837036, -9.003171920776367, -5.193542957305908, -3.352649211883545], [1.3101617097854614, -7.26729154586792, -2.505445718765259, -4.076066017150879, -1.5306662321090698, 1.8363758325576782, 1.2448135614395142, -4.289945125579834, 6.403095722198486, -9.828568458557129]], "p04_angular_multiscale__outputs": [[-3.4731061458587646, -2.744096517562866, 2.9317078590393066, -2.5619089603424072, 4.846881866455078, -8.877901077270508, -1.3609213829040527, -7.905419826507568, -1.9437137842178345, -7.239856243133545], [0.5777151584625244, -4.995563507080078, 1.5171540975570679, -3.7225916385650635, 1.7286261320114136, -3.4716639518737793, 1.073669195175171, -6.733187198638916, 1.106754779
... [551 more characters in messages.jsonl]
~~~~

### Step 32: Astra

Continuing with the next four planned inputs.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[59,93,197,134]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-4.362697601318359, -7.687353610992432, -10.356017112731934, -14.664435386657715, -11.240351676940918, 0.598747968673706, -4.93422794342041, 2.093217372894287, -8.199079513549805, 8.058260917663574], [-8.585762977600098, -4.496333599090576, -11.007917404174805, -11.980315208435059, -14.134491920471191, 2.029078960418701, -7.362616062164307, -0.7049522399902344, -11.563802719116211, 10.749156951904297], [-3.115497350692749, -3.751347541809082, 1.7464278936386108, -4.421795845031738, 4.046266078948975, -9.918379783630371, 0.9547573328018188, -9.344831466674805, -4.211606502532959, -5.840787887573242], [-7.841449737548828, -3.5983939170837402, -10.933537483215332, -11.672202110290527, -13.865172386169434, 0.7322386503219604, -7.656793117523193, -1.157447099685669, -14.071452140808105, 10.427085876464844]], "p06_uncentered_smooth__outputs": [[-4.062880516052246, -7.704259395599365, -10.459802627563477, -14.03883171081543, -9.455804824829102, 1.312324047088623, -6.259039402008057, 2.1038103103637695, -8.418387413024902, 7.413550853729248], [-5.963330268859863, -4.523030757904053, -12.481204986572266, -10.971055030822754, -12.120080947875977, 2.792299747467041, -7.312027931213379, 1.4578461647033691, -11.64677619934082, 8.84272289276123], [-4.144851207733154, -1.797455072402954, 1.9391487836837769, -3.803112268447876, 2.4501798152923584, -6.711262226104736, -1.29295814037323, -6.571787357330322, -3.669346332550049, -6.39529275894165], [-5.826781272888184, -3.7984185218811035, -12.53883171081543, -10.748053550720215, -12.809578895568848, 2.2630414962768555, -7.238523006439209, -0.03491821885108948, -12.94925594329834, 9.099710464477539]], "p02_angular_local__outputs": [[-3.949387311935425, -6.1568827629089355, -9.028422355651855, -13.538132667541504, -8.10284423828125, 0.05595489963889122, -4.871192455291748, 1.023863434791565, -7.137365341186523, 8.581026077270508], [-5.901159763336182, -3.7979736328125, -11.507329940795898, -11.098790168762207, -11.40771198272705, 1.9239740371704102, -6.466291904449463, 0.6763025522232056, -10.607240676879883, 9.810614585876465], [-1.7910926342010498, -3.511061191558838, 2.607367753982544, -3.3368566036224365, 4.237698554992676, -6.209432601928711, 0.4371994137763977, -7.522629737854004, -4.757702827453613, -4.326192378997803], [-5.763882637023926, -2.971439838409424, -11.2105712890625, -10.736414909362793, -11.674560546875, 1.2990878820419312, -6.443367958068848, -0.629548192024231, -11.684903144836426, 10.172601699829102]], "p04_angular_multiscale__outputs": [[-3.955073595046997, -6.511754512786865, -9.090168952941895, -13.225622177124023, -8.208760261535645, 0.3115096688270569, -4.774704456329346, 1.48273503780365, -8.065557479858398, 8.184314727783203], [-5.8963093757629395, -3.7847259044647217, -11.408998489379883, -10.492602348327637, -10.675857543945312, 1.776161789894104, -6.300716876983643, 1.271864891052246, -11.35053825378418, 9.445746421813
... [522 more characters in messages.jsonl]
~~~~

### Step 33: Astra

Continuing the finalist evaluation.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[61,199,136,71]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-1.790093183517456, -6.886108875274658, 3.022730588912964, -2.8879101276397705, 3.7358405590057373, -13.39975357055664, 5.95493221282959, -12.88070297241211, -7.488959789276123, -10.814311027526855], [-5.193559646606445, -5.789395332336426, -7.7469682693481445, -12.729840278625488, -8.679081916809082, -0.5370557904243469, -4.217688083648682, 2.0504934787750244, -8.476688385009766, 8.771139144897461], [0.4146173596382141, -3.1874732971191406, 4.267937183380127, -1.1884852647781372, 1.601867914199829, -6.485776424407959, -0.9370840191841125, -9.805309295654297, -4.405739784240723, -7.038804531097412], [-1.4293556213378906, -3.188183307647705, -0.4755384922027588, 3.4054453372955322, 0.8107619881629944, -3.8866496086120605, 0.8706672787666321, -4.626216411590576, -1.5171396732330322, -5.9370574951171875]], "p06_uncentered_smooth__outputs": [[-4.227403163909912, -4.846704959869385, 1.991519570350647, -2.3738298416137695, 1.6263164281845093, -12.404093742370605, 1.8689029216766357, -12.486257553100586, -6.07602071762085, -12.247539520263672], [-4.99452018737793, -7.2032952308654785, -9.340087890625, -12.266134262084961, -8.319686889648438, 1.0766016244888306, -5.96700382232666, 2.0665628910064697, -10.024497032165527, 6.468812465667725], [-1.8383991718292236, 0.10638603568077087, 0.9021966457366943, -0.21547505259513855, 1.4258424043655396, -8.156970977783203, 0.44629818201065063, -7.721362113952637, -3.572911262512207, -7.5340256690979], [-1.4072213172912598, -1.9020789861679077, -1.2188299894332886, 3.0324857234954834, 0.19704315066337585, -4.320547580718994, 0.7013353705406189, -3.9585795402526855, -1.1353100538253784, -5.547332286834717]], "p02_angular_local__outputs": [[-1.009145736694336, -6.478285312652588, 3.0074408054351807, -1.0454857349395752, 3.920635223388672, -11.21215534210205, 4.831160068511963, -12.159563064575195, -7.745905876159668, -10.117341995239258], [-4.816190719604492, -4.980599403381348, -7.854151725769043, -11.48906421661377, -6.425577163696289, -0.5796809196472168, -4.129952907562256, 1.1480367183685303, -8.368528366088867, 8.399114608764648], [-0.02713811583817005, -2.802064895629883, 2.54853892326355, -0.21893993020057678, 2.667550802230835, -8.149621963500977, 1.4205260276794434, -9.136421203613281, -4.672844886779785, -6.659506320953369], [-1.2991282939910889, -2.4422388076782227, -0.37949103116989136, 2.853783369064331, 0.6512961387634277, -4.176950931549072, 1.0582629442214966, -3.958766460418701, -1.7149943113327026, -5.292710781097412]], "p04_angular_multiscale__outputs": [[-1.3918216228485107, -6.49630880355835, 3.7479727268218994, -1.0448471307754517, 3.2395834922790527, -11.481876373291016, 4.176871299743652, -12.387933731079102, -7.303249835968018, -10.730354309082031], [-4.794110298156738, -5.317899703979492, -8.062494277954102, -11.10422420501709, -6.826871395111084, -0.34211280941963196, -4.31670618057251, 1.4218140840530396, -9.19059658050537
... [539 more characters in messages.jsonl]
~~~~

### Step 34: Astra

Continuing with the next planned batch.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[147,150,138,51]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[0.5585160255432129, -9.054088592529297, 8.87354850769043, -5.53817892074585, 1.8124333620071411, -11.311678886413574, -0.35523539781570435, -17.4906063079834, -7.196529865264893, -9.560684204101562], [6.608210563659668, -4.984766483306885, -0.6151398420333862, -0.8305387496948242, -4.896667003631592, -7.869685649871826, 4.6972551345825195, -14.734000205993652, -3.3711435794830322, -11.187787055969238], [2.761648416519165, -1.6827770471572876, 3.079970598220825, -0.7674132585525513, -4.530154228210449, -6.640507698059082, 0.8421226143836975, -14.309919357299805, -3.8316867351531982, -10.212800979614258], [-1.710208535194397, 11.90822696685791, -8.749308586120605, -0.752905011177063, -6.159012317657471, -6.62698221206665, -1.0197519063949585, -11.89356517791748, -6.007855415344238, -5.893887519836426]], "p06_uncentered_smooth__outputs": [[-2.1235873699188232, -2.359548330307007, 3.152848720550537, -5.9608683586120605, 0.6727384328842163, -12.263279914855957, 1.1810362339019775, -14.346948623657227, -6.154874324798584, -10.958555221557617], [6.088846206665039, -4.432500839233398, -0.9081501960754395, 0.0541134774684906, -5.5855183601379395, -6.607828140258789, 3.231247901916504, -14.978796005249023, -2.255678176879883, -11.672210693359375], [2.474581241607666, -0.1637619137763977, -0.09237957000732422, 0.20418253540992737, -2.4634947776794434, -7.205250263214111, 1.8486874103546143, -11.827900886535645, -3.8157708644866943, -8.225915908813477], [-0.6341863870620728, 8.093798637390137, -4.810276508331299, 3.5881400108337402, -6.290043354034424, -5.115140914916992, -1.2617334127426147, -14.62409782409668, -7.476343154907227, -5.834758758544922]], "p02_angular_local__outputs": [[1.5700860023498535, -4.858202934265137, 5.083321571350098, -5.5440826416015625, 3.1344175338745117, -10.85716438293457, 2.5742852687835693, -14.805398941040039, -6.898284435272217, -7.878920078277588], [6.685230255126953, -5.466446876525879, 0.29149121046066284, -0.07631397247314453, -5.587327480316162, -6.039209365844727, 3.748715400695801, -15.407596588134766, -2.754279375076294, -10.96760082244873], [3.9506497383117676, -2.4267024993896484, 1.3743417263031006, 0.003867119550704956, -2.0786705017089844, -5.950183868408203, 1.840519905090332, -12.784759521484375, -3.727415084838867, -7.374303340911865], [-1.508796215057373, 8.55278205871582, -4.831841468811035, 3.3976709842681885, -6.310329914093018, -4.586818218231201, -1.7197487354278564, -14.332558631896973, -6.669834613800049, -6.742012023925781]], "p04_angular_multiscale__outputs": [[0.6889061331748962, -4.66002893447876, 5.236339569091797, -5.235768795013428, 2.824493169784546, -11.072834968566895, 3.3482706546783447, -14.376428604125977, -7.30734395980835, -8.556821823120117], [6.764883995056152, -5.797461032867432, 0.21748130023479462, -0.31209510564804077, -4.928534984588623, -6.676690578460693, 3.7778990268707275, -15.327659606933594, -2.9353947639465
... [543 more characters in messages.jsonl]
~~~~

### Step 35: Astra

Continuing the unchanged comparison.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[84,33,176,69]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[2.5307092666625977, -3.842111587524414, 0.8074236512184143, 0.2882165014743805, -1.61005437374115, -7.118474006652832, 3.5933735370635986, -8.712389945983887, -2.1158974170684814, -7.790729522705078], [-1.7095355987548828, -2.1921920776367188, -0.3954656720161438, 1.7975802421569824, 2.382540464401245, -4.071137428283691, 0.2879457175731659, -3.5109827518463135, -0.7731771469116211, -4.569284439086914], [4.341100215911865, -4.817376613616943, 0.04321365803480148, -0.1550329625606537, -4.204502105712891, -4.58929443359375, 3.5507891178131104, -8.92658805847168, -2.3810713291168213, -7.555417537689209], [10.053030014038086, -8.2010498046875, 0.7075609564781189, -0.8374079465866089, -5.618332386016846, -11.399312973022461, 5.889276027679443, -21.313491821289062, -5.179829120635986, -16.27257537841797]], "p06_uncentered_smooth__outputs": [[2.6376280784606934, -3.9696483612060547, -0.5375024676322937, 0.40513718128204346, -2.3186511993408203, -6.634424209594727, 2.38053035736084, -7.668893814086914, -0.325944721698761, -7.050639629364014], [-2.7392098903656006, -1.2393956184387207, -0.5493636727333069, 1.90950608253479, 1.4968292713165283, -4.164077281951904, -0.09343450516462326, -1.3904913663864136, 0.3639591932296753, -4.4159979820251465], [3.1176178455352783, -4.176493167877197, -1.1440874338150024, 1.7364178895950317, -3.74497652053833, -4.605668544769287, 2.2677218914031982, -9.303945541381836, -1.7656956911087036, -7.894055366516113], [8.204638481140137, -6.835428714752197, -0.6375219821929932, -0.26487043499946594, -7.052934169769287, -10.890548706054688, 5.174935817718506, -21.51674461364746, -3.3390212059020996, -17.60166358947754]], "p02_angular_local__outputs": [[3.6876914501190186, -5.525819301605225, 1.1124498844146729, -0.011615282855927944, -1.6758708953857422, -6.599852561950684, 3.3746039867401123, -8.361926078796387, -1.0422170162200928, -6.889434814453125], [-2.1833078861236572, -2.1365041732788086, 0.1513410061597824, 1.8223388195037842, 2.1029341220855713, -4.701436519622803, 0.7932150363922119, -2.6223390102386475, -0.7474686503410339, -4.333440780639648], [3.5415449142456055, -5.008941650390625, 0.0013462454080581665, 1.4569228887557983, -3.694324493408203, -4.583292007446289, 2.927772283554077, -9.593021392822266, -2.1337082386016846, -7.7568583488464355], [9.203014373779297, -8.25607681274414, 1.3297922611236572, -0.23820745944976807, -6.712144374847412, -10.293645858764648, 6.233975887298584, -21.831396102905273, -4.358234882354736, -16.576662063598633]], "p04_angular_multiscale__outputs": [[3.510054588317871, -5.533421516418457, 1.068750023841858, 0.07994509488344193, -1.4855561256408691, -6.5266642570495605, 3.293189764022827, -8.214986801147461, -1.301871657371521, -6.895535945892334], [-2.5118954181671143, -2.5346531867980957, 0.15822461247444153, 1.980680227279663, 1.7222195863723755, -4.7443528175354, 0.5268643498420715, -2.768108367919922, -0.180009856
... [545 more characters in messages.jsonl]
~~~~

### Step 36: Astra

Continuing with the next planned batch.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[26,15,34,103]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-7.326018333435059, -6.868475437164307, -12.44538402557373, -17.259809494018555, -18.390213012695312, 1.941548228263855, -8.250214576721191, -0.9423067569732666, -14.610161781311035, 13.262434959411621], [3.204439640045166, -15.959352493286133, -3.9639909267425537, -7.056972980499268, -2.055927276611328, -2.5973105430603027, -1.4540748596191406, -14.207067489624023, 9.260139465332031, -20.177595138549805], [2.3715503215789795, -4.153345584869385, 1.8893340826034546, -0.5736019611358643, -1.035603642463684, -4.624778747558594, 2.6629908084869385, -7.0403594970703125, -1.2560508251190186, -6.549968242645264], [-0.32883021235466003, -3.0547382831573486, -0.320945143699646, -2.4215943813323975, -0.8862942457199097, -0.9007805585861206, -0.48381832242012024, -2.0151822566986084, 3.991316318511963, -4.5802459716796875]], "p06_uncentered_smooth__outputs": [[-5.039090156555176, -7.192372798919678, -15.544293403625488, -16.4620418548584, -16.19961166381836, 3.1736156940460205, -8.502643585205078, -0.15717002749443054, -14.781013488769531, 11.416568756103516], [3.1341302394866943, -12.3403959274292, -2.748699903488159, -7.747166156768799, -1.5037972927093506, 2.8849244117736816, 2.0754623413085938, -8.900223731994629, 8.650749206542969, -16.4601993560791], [1.5468807220458984, -3.376413345336914, 0.28308790922164917, -0.5612908601760864, -1.0208934545516968, -5.601870536804199, 2.329437017440796, -6.674466609954834, -0.5789000988006592, -6.747313499450684], [0.3428403437137604, -2.922389030456543, -0.4170125722885132, -1.3766767978668213, 0.23271599411964417, -0.7833148241043091, 0.13226427137851715, -2.302948236465454, 3.405449390411377, -4.428868293762207]], "p02_angular_local__outputs": [[-5.084624767303467, -6.244191646575928, -14.303315162658691, -16.655834197998047, -15.63942813873291, 2.2086586952209473, -7.847937107086182, -1.1021851301193237, -13.458200454711914, 12.68420696258545], [3.360536813735962, -11.330361366271973, -2.8943943977355957, -8.231791496276855, -1.2445141077041626, 2.5681533813476562, 2.58415150642395, -9.244363784790039, 8.097267150878906, -15.70479679107666], [2.9437923431396484, -5.0678229331970215, 1.581827998161316, -1.1940875053405762, -0.14546063542366028, -5.449559211730957, 3.1575589179992676, -7.91251802444458, -0.6890636086463928, -6.7306318283081055], [1.0724155902862549, -4.008683204650879, -0.2475883811712265, -2.3017547130584717, 0.6244724988937378, -1.6223691701889038, 1.1425883769989014, -3.961745262145996, 2.8497650623321533, -4.884308815002441]], "p04_angular_multiscale__outputs": [[-4.936413764953613, -6.242551326751709, -14.34872817993164, -15.83815860748291, -14.424542427062988, 1.7782787084579468, -7.339053630828857, -0.03018590807914734, -14.014930725097656, 12.057549476623535], [2.8415024280548096, -13.28077220916748, -2.629223585128784, -7.682694911956787, -1.5661317110061646, 2.417729616165161, 2.214658498764038, -9.654298782348633, 8.7
... [553 more characters in messages.jsonl]
~~~~

### Step 37: Astra

Continuing the fixed finalist comparison.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[195,98,38,148]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-1.7252700328826904, -1.4756999015808105, 1.0904864072799683, 2.2689950466156006, 2.4443349838256836, -6.579925060272217, -0.5748700499534607, -7.941453456878662, -3.971811294555664, -7.302600860595703], [2.514925241470337, -2.100761651992798, 0.5440661907196045, -1.7032527923583984, -2.2198662757873535, -2.159703254699707, 1.5012154579162598, -5.842498779296875, 1.8726741075515747, -5.643856525421143], [-0.8040390014648438, -3.677687168121338, -0.012231588363647461, 2.1077067852020264, 1.7016242742538452, -5.054574012756348, 0.7836916446685791, -6.380241870880127, -2.112448215484619, -6.081631183624268], [3.453707218170166, -6.298193454742432, -0.4904371500015259, -2.1033103466033936, -0.22381025552749634, -10.368359565734863, 5.817450046539307, -11.408315658569336, -1.2555509805679321, -10.39947509765625]], "p06_uncentered_smooth__outputs": [[-2.30654239654541, 0.7248952388763428, 0.25189077854156494, 1.5190377235412598, 1.4010823965072632, -7.240501403808594, 0.05789082497358322, -7.147315502166748, -4.186479091644287, -7.323756217956543], [2.81618332862854, -2.1199874877929688, -0.19059133529663086, -1.5341815948486328, -1.4422928094863892, -1.9386415481567383, 1.224954605102539, -6.191296100616455, 1.5448752641677856, -6.031493186950684], [-1.2136268615722656, -1.8774418830871582, -0.7230492234230042, 2.2490999698638916, 0.6890756487846375, -5.409714698791504, 0.7917440533638, -4.359777927398682, -1.1378390789031982, -5.756561279296875], [2.7233362197875977, -5.88173770904541, -0.04730498790740967, -0.2747112214565277, -2.3116679191589355, -8.171540260314941, 3.685124397277832, -10.090970993041992, -0.48253321647644043, -10.364117622375488]], "p02_angular_local__outputs": [[-1.4012895822525024, -1.3388348817825317, 1.718707799911499, 1.6470928192138672, 2.487602710723877, -7.117708206176758, 0.6005766987800598, -7.637064456939697, -5.007103443145752, -6.731285572052002], [3.407033681869507, -3.3204355239868164, 0.19961285591125488, -1.9354658126831055, -1.4553987979888916, -2.175377130508423, 1.3743298053741455, -7.752552509307861, 1.6323189735412598, -6.791047096252441], [-0.3340063691139221, -3.326417922973633, 0.695973813533783, 2.0272598266601562, 1.5682969093322754, -6.0214056968688965, 2.0383336544036865, -5.592789649963379, -2.431231737136841, -5.900458812713623], [4.013404846191406, -7.5235795974731445, 1.5445364713668823, -0.6591711044311523, -1.3749412298202515, -7.854629993438721, 5.228675842285156, -10.38675308227539, -1.2518157958984375, -10.003219604492188]], "p04_angular_multiscale__outputs": [[-1.9722998142242432, -1.563647747039795, 1.6654341220855713, 1.9041016101837158, 2.379708766937256, -7.187614440917969, 0.561358630657196, -7.655397891998291, -4.898519992828369, -6.854970455169678], [3.2221484184265137, -3.365483045578003, 0.23738019168376923, -1.9258854389190674, -1.2775981426239014, -2.4064478874206543, 1.4699203968048096, -7.5070390701293945, 1.63601
... [549 more characters in messages.jsonl]
~~~~

### Step 38: Astra

Continuing with the next four inputs.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[156,137,20,118]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-1.3408491611480713, -1.9863126277923584, -1.1130272150039673, 3.913831949234009, 2.040797472000122, -5.336016654968262, 0.6222411394119263, -5.948562145233154, -1.6814194917678833, -5.1823906898498535], [-0.512952983379364, 15.461209297180176, -9.902790069580078, -2.432933807373047, -7.54882287979126, -8.392070770263672, -1.1455271244049072, -15.567132949829102, -8.066457748413086, -8.431351661682129], [3.8286240100860596, -2.615488052368164, -1.9048103094100952, 0.5027849674224854, -4.068731784820557, -8.105138778686523, 4.6981072425842285, -12.088155746459961, -4.995554447174072, -9.170011520385742], [0.016382889822125435, -2.554020881652832, -1.0941804647445679, -4.288529396057129, -1.0924776792526245, -3.4242377281188965, -1.2990235090255737, -5.388702392578125, 7.376652717590332, -5.529503345489502]], "p06_uncentered_smooth__outputs": [[-1.2698047161102295, -1.3505197763442993, -1.0247352123260498, 2.5590660572052, 0.2674030661582947, -4.328398704528809, 0.5916500687599182, -3.6460554599761963, -0.8077363967895508, -5.00580358505249], [0.22796981036663055, 9.50239086151123, -5.864448547363281, 4.205655097961426, -7.890721797943115, -7.387259006500244, -1.3842978477478027, -19.045663833618164, -9.075180053710938, -7.572889804840088], [3.6320502758026123, -3.2226009368896484, -1.5129079818725586, 2.5685617923736572, -4.1576385498046875, -5.982536315917969, 2.3877933025360107, -12.213319778442383, -3.9056625366210938, -9.025705337524414], [2.1966419219970703, -2.9796504974365234, -0.9223327040672302, -4.256469249725342, -0.26361894607543945, -1.6589488983154297, -0.7223612666130066, -4.533829212188721, 5.489367485046387, -4.8375749588012695]], "p02_angular_local__outputs": [[-1.1975066661834717, -2.1708037853240967, -0.08091114461421967, 2.4763906002044678, 0.9031608700752258, -4.586383819580078, 1.0620691776275635, -3.7810096740722656, -1.6007999181747437, -4.6901021003723145], [-1.066817283630371, 10.549718856811523, -5.818699836730957, 3.7570526599884033, -8.046445846557617, -7.186260223388672, -1.8041050434112549, -18.96147346496582, -7.975209712982178, -9.190143585205078], [3.8914902210235596, -4.128118991851807, -0.17450906336307526, 2.540992498397827, -3.9179110527038574, -5.698342800140381, 2.9491775035858154, -12.493215560913086, -4.195964813232422, -8.942533493041992], [2.621612548828125, -3.5250277519226074, -0.5837767720222473, -4.551224231719971, 0.11283009499311447, -1.8824294805526733, -0.4905921518802643, -5.67786979675293, 5.302341938018799, -5.46895694732666]], "p04_angular_multiscale__outputs": [[-1.392052412033081, -2.6200802326202393, -0.15198013186454773, 2.766815662384033, 0.709155261516571, -4.536018371582031, 0.8924041390419006, -4.11954402923584, -1.2775228023529053, -4.714637279510498], [0.5332445502281189, 10.057507514953613, -5.948131561279297, 3.7514116764068604, -8.310929298400879, -7.4731035232543945, -1.1920666694641113, -19.115201950073242, -9.
... [555 more characters in messages.jsonl]
~~~~

### Step 39: Astra

Continuing the fixed finalist comparison.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[72,41,35,50]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-0.8698167204856873, -7.19474458694458, 4.0147294998168945, -5.379517078399658, 6.262847423553467, -11.87076187133789, -0.4026991128921509, -14.470359802246094, -3.095301389694214, -11.748126029968262], [1.3314340114593506, -7.2126851081848145, 6.707332134246826, -3.3559510707855225, -0.5016876459121704, -7.874608039855957, 1.2287535667419434, -13.062859535217285, -4.847036838531494, -9.236433982849121], [-4.094638824462891, -7.947416305541992, -10.789346694946289, -10.719391822814941, -14.271224021911621, 1.8203200101852417, -5.8189215660095215, -0.21324628591537476, -5.792092323303223, 6.904025554656982], [-0.28305289149284363, 8.680514335632324, -7.405317306518555, 0.465435653924942, -4.879002571105957, -4.726734161376953, -1.2000868320465088, -10.550594329833984, -4.324366092681885, -5.836184978485107]], "p06_uncentered_smooth__outputs": [[-3.6443898677825928, -4.307339191436768, 2.465733766555786, -5.105859279632568, 3.070136308670044, -10.47567081451416, -0.07067292928695679, -11.765576362609863, -2.9306037425994873, -12.156122207641602], [-1.2165765762329102, -3.645669460296631, 2.1262075901031494, -3.460975408554077, -0.1243758425116539, -10.01796817779541, 2.129865884780884, -11.771092414855957, -4.712713241577148, -9.703158378601074], [-2.915508985519409, -5.769374370574951, -9.597221374511719, -9.915898323059082, -10.046990394592285, 1.465349555015564, -4.52962589263916, 1.9625144004821777, -5.989331245422363, 6.181422233581543], [-0.5123269557952881, 6.353322505950928, -4.526864051818848, 3.5286667346954346, -5.574320316314697, -3.9216041564941406, -0.8546198010444641, -11.544843673706055, -5.49141788482666, -4.619107246398926]], "p02_angular_local__outputs": [[-0.8167561292648315, -6.838743209838867, 3.662635564804077, -5.397589683532715, 5.410068035125732, -9.640463829040527, 2.1081554889678955, -12.622915267944336, -4.284251689910889, -10.209839820861816], [1.8911871910095215, -5.292906761169434, 3.4043052196502686, -2.876300096511841, 1.751696228981018, -8.593379974365234, 3.687685012817383, -11.914738655090332, -5.077284812927246, -7.513002395629883], [-2.736379384994507, -5.108431339263916, -8.68101692199707, -9.885573387145996, -9.532393455505371, 0.7856624722480774, -3.8857762813568115, 1.0111318826675415, -4.630177021026611, 6.704497814178467], [-1.3407819271087646, 6.68793249130249, -4.677202224731445, 3.1390607357025146, -5.441573619842529, -3.583907127380371, -1.1819829940795898, -10.807600021362305, -5.049694538116455, -5.273916244506836]], "p04_angular_multiscale__outputs": [[-1.4959571361541748, -7.157939910888672, 4.204554557800293, -4.914242267608643, 4.2732954025268555, -10.030726432800293, 2.038569211959839, -12.831857681274414, -3.9246654510498047, -11.00960922241211], [1.3206493854522705, -5.400352478027344, 3.732781410217285, -2.741102695465088, 1.7283941507339478, -8.7433443069458, 3.793177843093872, -11.655927658081055, -5.287186145782471, -8.21
... [534 more characters in messages.jsonl]
~~~~

### Step 40: Astra

Continuing with the next planned batch.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[82,168,120,78]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-0.5370727181434631, -5.301100730895996, 1.9799107313156128, -2.1078226566314697, 2.3533596992492676, -7.561751365661621, 2.71126651763916, -6.3861212730407715, -1.7876241207122803, -6.784394264221191], [2.491199254989624, -4.594671249389648, -0.01957888901233673, -0.4028739333152771, -2.6064329147338867, -3.6914052963256836, 1.8851299285888672, -9.706012725830078, 0.2035319060087204, -7.625145435333252], [-0.9681642651557922, -8.600950241088867, 1.2861868143081665, -2.5366902351379395, 3.4852147102355957, -13.30054759979248, 8.386957168579102, -11.500954627990723, -5.841469764709473, -10.477177619934082], [0.3157486617565155, -2.0869696140289307, -2.452906608581543, 4.354218482971191, -1.4881294965744019, -5.216630935668945, -0.5597550272941589, -7.2225775718688965, -0.3793841600418091, -3.1670100688934326]], "p06_uncentered_smooth__outputs": [[-2.133632183074951, -3.982173442840576, 0.3865050673484802, -0.45570218563079834, 1.034367561340332, -6.47512674331665, 1.3554465770721436, -5.166317462921143, -0.5993349552154541, -6.947661399841309], [2.2714197635650635, -3.534677505493164, -0.05932673066854477, -0.8304914236068726, -1.7788020372390747, -1.9153116941452026, 2.0289111137390137, -6.1671271324157715, 0.01958637684583664, -6.654050350189209], [-4.746107578277588, -8.2067232131958, 1.0562421083450317, -1.7634286880493164, 0.5363380908966064, -12.445219039916992, 2.907170534133911, -11.14841079711914, -4.049241542816162, -12.661314964294434], [0.39257222414016724, -0.6057881116867065, -1.892986536026001, 2.418633460998535, -2.5952842235565186, -2.3719029426574707, 0.6007991433143616, -3.852708339691162, -1.035239338874817, -2.589627265930176]], "p02_angular_local__outputs": [[-0.041684165596961975, -5.3342156410217285, 1.2080268859863281, -0.7269222736358643, 2.3338546752929688, -6.441352367401123, 3.362149238586426, -6.266185283660889, -1.4322104454040527, -6.098723888397217], [3.1769208908081055, -4.911717891693115, 0.6435572504997253, -1.8322341442108154, -1.5162537097930908, -2.2751882076263428, 2.6155874729156494, -7.774677753448486, 0.08053793013095856, -6.842289924621582], [-1.1356446743011475, -8.439845085144043, 1.635201334953308, -1.101357340812683, 3.358429431915283, -11.702017784118652, 6.98403787612915, -10.700386047363281, -5.745113372802734, -10.424020767211914], [0.13504070043563843, -1.0204182863235474, -1.2427866458892822, 2.1134555339813232, -2.3133373260498047, -3.168123245239258, 0.8134104013442993, -3.929823398590088, -1.5747319459915161, -2.1039953231811523]], "p04_angular_multiscale__outputs": [[-0.42000964283943176, -5.581524848937988, 1.7787889242172241, -0.6867598295211792, 1.7806733846664429, -6.761062145233154, 2.9731814861297607, -6.486486911773682, -1.0726975202560425, -6.577507972717285], [2.910916805267334, -5.337745189666748, 0.7991473078727722, -1.6832621097564697, -1.358335018157959, -2.2309329509735107, 2.6897709369659424, -7.49763965606689
... [564 more characters in messages.jsonl]
~~~~

### Step 41: Astra

Continuing the finalist evaluation.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[11,172,85,107]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[0.6343881487846375, -5.0427350997924805, -2.4164812564849854, -3.868163824081421, -3.646350860595703, -4.606786251068115, 1.3221468925476074, -3.6347150802612305, 9.256207466125488, -6.058689117431641], [-6.0923075675964355, -12.393529891967773, -6.502413272857666, -10.214977264404297, -5.304466724395752, 8.710625648498535, -5.594231605529785, 1.3346164226531982, -0.42667466402053833, -7.434008598327637], [4.701825141906738, -3.903426170349121, -0.15069077908992767, -0.5438692569732666, -1.7550768852233887, -6.60848331451416, 2.5770089626312256, -8.880733489990234, -1.3949953317642212, -6.72222375869751], [9.909748077392578, -6.660256862640381, -0.9621205925941467, -2.6488285064697266, -7.812622547149658, -8.66881275177002, 3.4080770015716553, -21.39704132080078, -0.8649826645851135, -15.678962707519531]], "p06_uncentered_smooth__outputs": [[1.9387966394424438, -5.346816539764404, -0.9324676394462585, -2.8529679775238037, -0.8461081385612488, -3.2592976093292236, 1.2657252550125122, -2.716233491897583, 7.179135322570801, -6.169572353363037], [-4.148463726043701, -11.022734642028809, -8.148001670837402, -8.373827934265137, -3.400290012359619, 7.663620471954346, -4.522603988647461, -1.1281647682189941, -1.1639479398727417, -7.67185640335083], [3.0639312267303467, -4.12357759475708, -0.4956046938896179, 0.38393861055374146, -2.883493423461914, -5.794261932373047, 2.44948148727417, -8.272649765014648, -0.4980626702308655, -7.498382091522217], [8.526895523071289, -4.820464611053467, -0.621205747127533, -2.3232414722442627, -6.101852893829346, -8.097996711730957, 4.117412090301514, -19.188688278198242, -1.2747457027435303, -14.856693267822266]], "p02_angular_local__outputs": [[2.3331210613250732, -5.831172943115234, -0.8359693884849548, -3.254613161087036, -0.7837358117103577, -3.653637647628784, 1.4568331241607666, -3.55537748336792, 7.2953057289123535, -6.844024181365967], [-3.268195390701294, -9.853998184204102, -8.05802059173584, -8.741066932678223, -2.7348971366882324, 7.690214157104492, -3.3025834560394287, -1.6589676141738892, -1.3438771963119507, -7.373147487640381], [3.9574086666107178, -5.733834743499756, 0.9943954348564148, -0.027943897992372513, -2.3744308948516846, -5.812132358551025, 3.3942317962646484, -8.924163818359375, -1.1673893928527832, -7.290969371795654], [9.128284454345703, -5.911024570465088, 0.5725400447845459, -2.345024824142456, -6.344743251800537, -7.360965728759766, 4.442066669464111, -19.85733413696289, -1.5790523290634155, -14.533846855163574]], "p04_angular_multiscale__outputs": [[2.184438943862915, -6.084499835968018, -0.6377694010734558, -3.2180492877960205, -0.909358561038971, -3.432772636413574, 1.7593498229980469, -3.485320568084717, 7.0290656089782715, -6.500687122344971], [-4.253227710723877, -11.350534439086914, -7.8294267654418945, -7.974222660064697, -3.48081636428833, 6.940281867980957, -4.372480869293213, -2.111798048019409, 0.147432684898376
... [541 more characters in messages.jsonl]
~~~~

### Step 42: Astra

Continuing with the next planned batch.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[127,108,183,77]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[0.5810798406600952, -5.297844886779785, -2.780740737915039, -4.415099143981934, -3.3603529930114746, -4.2143635749816895, 1.2358150482177734, -3.9979043006896973, 10.225048065185547, -5.866604328155518], [-1.0186057090759277, -6.468918323516846, 4.242775917053223, -3.6163196563720703, 2.6349680423736572, -10.040172576904297, 3.4930408000946045, -12.601110458374023, -8.211509704589844, -11.819072723388672], [-1.649825930595398, 12.98279094696045, -8.658714294433594, 0.3756447732448578, -7.256257057189941, -8.349472045898438, -1.1389575004577637, -16.518543243408203, -6.858614921569824, -7.885176181793213], [0.34815090894699097, -5.769262790679932, -1.9650284051895142, -7.03913688659668, -3.0351357460021973, -1.359398365020752, 1.2620049715042114, -4.712279796600342, 5.405921459197998, -4.781954765319824]], "p06_uncentered_smooth__outputs": [[1.9232312440872192, -5.351803779602051, -1.0889081954956055, -3.442340135574341, -0.8674264550209045, -2.6498615741729736, 0.8927226066589355, -2.667274236679077, 7.316433906555176, -5.836568355560303], [-2.4512906074523926, -3.648655414581299, 1.961239218711853, -2.6081759929656982, 0.7377468943595886, -10.340733528137207, 1.931137204170227, -12.66385269165039, -6.1562371253967285, -11.252408027648926], [-0.19999940693378448, 8.440600395202637, -5.081357955932617, 4.258365154266357, -6.616150379180908, -7.017610549926758, -1.2361714839935303, -17.2283992767334, -8.319502830505371, -7.665905475616455], [1.8818594217300415, -5.151340007781982, -1.9989532232284546, -5.8531928062438965, -1.9109108448028564, 0.4578380584716797, 0.1762288361787796, -2.5480399131774902, 2.645357131958008, -3.422314167022705]], "p02_angular_local__outputs": [[2.331822395324707, -5.88707971572876, -0.8949732780456543, -3.834760904312134, -0.7007845640182495, -3.1147077083587646, 1.199295997619629, -3.6689329147338867, 7.311795711517334, -6.4024553298950195], [0.5555275678634644, -5.4634013175964355, 3.315925359725952, -1.908137321472168, 2.7852487564086914, -8.634102821350098, 3.9919826984405518, -12.698108673095703, -7.027461528778076, -9.720491409301758], [-1.1105552911758423, 9.13597583770752, -5.201413154602051, 3.8864052295684814, -6.746328353881836, -6.746187686920166, -1.6344438791275024, -17.008420944213867, -7.499257564544678, -8.792545318603516], [2.1597137451171875, -5.271057605743408, -0.5601181387901306, -5.767932415008545, -0.40951263904571533, -1.5495113134384155, 1.800096035003662, -4.586333751678467, 3.2092583179473877, -3.6965465545654297]], "p04_angular_multiscale__outputs": [[2.1942484378814697, -6.13097620010376, -0.7334702610969543, -3.832967519760132, -0.8585414886474609, -2.911935806274414, 1.5334672927856445, -3.5803942680358887, 7.108414173126221, -6.136955261230469], [-0.0008818786591291428, -5.578083515167236, 3.806375741958618, -1.6590451002120972, 2.367953300476074, -8.912371635437012, 3.7276499271392822, -12.786060333251953, -6.9702310562
... [551 more characters in messages.jsonl]
~~~~

### Step 43: Astra

Continuing the unchanged finalist comparison.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[152,114,119,175]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[0.3411814868450165, -15.688584327697754, -8.628233909606934, -12.588189125061035, -4.672313213348389, -3.1866507530212402, -6.153881549835205, -15.432219505310059, 7.883605480194092, -16.726099014282227], [3.0171406269073486, -3.2669882774353027, -1.3558822870254517, -0.18311861157417297, -3.8210644721984863, -4.893393516540527, 1.8307528495788574, -5.604807376861572, -1.7797237634658813, -4.04015588760376], [-1.0287625789642334, -2.5387187004089355, -1.3770445585250854, 7.548149585723877, -0.36401504278182983, -6.361177444458008, -0.3607824146747589, -11.376091957092285, -5.955803871154785, -8.662444114685059], [0.01622273214161396, -6.617224216461182, 6.276213645935059, -3.7520711421966553, 1.819493293762207, -10.66474437713623, 1.6498003005981445, -14.09350299835205, -5.825098991394043, -8.250645637512207]], "p06_uncentered_smooth__outputs": [[1.9129695892333984, -11.296704292297363, -5.418999671936035, -11.630650520324707, -1.559340476989746, 4.392297267913818, -2.566267251968384, -7.117347240447998, 9.634543418884277, -12.684382438659668], [1.334761381149292, -2.457683563232422, -0.9748073220252991, 1.5923564434051514, -2.855370044708252, -3.1244120597839355, 1.1068446636199951, -5.521646022796631, -1.3310257196426392, -4.408999443054199], [-1.207623839378357, -0.0521598756313324, -2.797302007675171, 5.727383613586426, -2.084850311279297, -6.280689239501953, 0.6446251273155212, -9.363946914672852, -5.95710563659668, -7.837779998779297], [-2.3645436763763428, -2.2411158084869385, 2.4133551120758057, -3.6494011878967285, 0.63714200258255, -12.757481575012207, 1.3020062446594238, -13.215398788452148, -6.310329914093018, -10.826945304870605]], "p02_angular_local__outputs": [[1.8073995113372803, -10.289572715759277, -5.83965539932251, -11.8298921585083, -1.361682653427124, 4.270762920379639, -2.696406602859497, -7.1043524742126465, 9.008090019226074, -12.10634708404541], [2.0415902137756348, -3.298109292984009, -0.076781265437603, 0.9107462167739868, -2.586568832397461, -3.4302563667297363, 1.8367376327514648, -6.383415222167969, -2.1077136993408203, -4.07688045501709], [-1.3113021850585938, -0.40473881363868713, -1.913614273071289, 5.505649566650391, -1.6521344184875488, -6.255816459655762, 0.7858008742332458, -8.802295684814453, -6.30972146987915, -7.370484828948975], [1.044403076171875, -4.55033540725708, 4.362386703491211, -2.623305559158325, 2.871593475341797, -11.120621681213379, 2.9635281562805176, -13.513544082641602, -7.396229267120361, -8.013815879821777]], "p04_angular_multiscale__outputs": [[1.409398078918457, -12.085530281066895, -5.319618225097656, -11.617417335510254, -1.9699820280075073, 4.449416160583496, -2.7627439498901367, -7.361049175262451, 9.930581092834473, -13.014302253723145], [2.0979578495025635, -3.535409927368164, -0.08143442124128342, 0.7873983383178711, -2.3625783920288086, -3.6261253356933594, 1.8519684076309204, -6.3439717292785645, -2.316701889038
... [540 more characters in messages.jsonl]
~~~~

### Step 44: Astra

Continuing with the next planned inputs.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[131,144,112,97]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[5.329860687255859, -4.841642379760742, 1.4307233095169067, -0.39333829283714294, -2.491292953491211, -8.448075294494629, 3.633206844329834, -12.274702072143555, -3.2250137329101562, -9.616541862487793], [6.3946990966796875, -4.930795192718506, -0.7058494687080383, 1.0056724548339844, -3.3323111534118652, -7.2991437911987305, 2.5878512859344482, -12.095932006835938, -3.1193981170654297, -8.30295181274414], [9.758560180664062, -5.912757396697998, 1.6953092813491821, -1.4208178520202637, -4.208153247833252, -9.189953804016113, 3.6129932403564453, -19.82500648498535, -3.8839006423950195, -15.505165100097656], [0.593479573726654, -6.011845588684082, -3.089362382888794, -4.720545291900635, -3.341583728790283, -0.23375216126441956, -0.5817497968673706, -3.163282871246338, 8.262928009033203, -6.360576629638672]], "p06_uncentered_smooth__outputs": [[4.137792110443115, -4.354420185089111, -0.2530556917190552, -0.019666403532028198, -3.3624179363250732, -8.354269027709961, 2.8663415908813477, -11.566908836364746, -1.515439510345459, -9.601554870605469], [4.493618965148926, -3.869556188583374, -0.9016741514205933, 1.032726526260376, -4.34248685836792, -6.824892044067383, 2.68338942527771, -12.086949348449707, -2.202617645263672, -9.42974853515625], [5.50499153137207, -4.463520526885986, 0.04725715145468712, -0.9529446363449097, -4.2396464347839355, -10.176920890808105, 4.6948113441467285, -17.74460220336914, -3.260948657989502, -14.991888999938965], [1.3514800071716309, -5.494583606719971, -1.4976226091384888, -3.4114038944244385, -0.8997127413749695, 0.02535441890358925, 0.431377112865448, -3.1263747215270996, 6.681555271148682, -6.61701774597168]], "p02_angular_local__outputs": [[5.396303176879883, -5.918215274810791, 1.6440002918243408, -0.3661220371723175, -2.643371820449829, -8.096405982971191, 4.013914108276367, -12.291084289550781, -2.4890050888061523, -8.815589904785156], [5.23484468460083, -5.144282817840576, 0.5367838740348816, 0.768722653388977, -4.066620826721191, -6.505895614624023, 3.42521333694458, -12.617267608642578, -2.769456624984741, -8.900594711303711], [7.165067672729492, -6.829178333282471, 2.394057512283325, -0.9675602912902832, -3.2474563121795654, -9.54596996307373, 5.215785503387451, -18.29769515991211, -3.7042431831359863, -14.24146556854248], [1.6871099472045898, -5.82431697845459, -1.606472134590149, -4.028930187225342, -0.7787582874298096, -0.04554952308535576, 0.7500694990158081, -4.1808247566223145, 6.5367655754089355, -7.189193248748779]], "p04_angular_multiscale__outputs": [[5.105860233306885, -5.959859371185303, 1.4918946027755737, -0.38682878017425537, -2.190748929977417, -8.378885269165039, 3.9463794231414795, -11.886679649353027, -2.722623825073242, -8.93130111694336], [5.248891830444336, -5.318907737731934, 0.33673757314682007, 0.6807222366333008, -3.6187119483947754, -6.898751258850098, 3.4201650619506836, -12.549442291259766, -3.0067641735076904, -9.1
... [535 more characters in messages.jsonl]
~~~~

### Step 45: Astra

Continuing the fixed finalist comparison.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[22,170,62,181]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-7.405216217041016, -7.314448833465576, -6.796565532684326, -7.595395088195801, -5.789177417755127, 1.8513280153274536, -6.535146236419678, 6.69816255569458, 0.0803280770778656, 0.4017144739627838], [-7.21967887878418, -6.791647434234619, -5.486444473266602, -7.35557222366333, -4.509692668914795, 1.4786661863327026, -5.425340175628662, 8.222731590270996, -2.553218126296997, -0.1250087469816208], [0.9710724949836731, -2.730548620223999, -1.437005877494812, 5.889941692352295, -2.018587112426758, -5.700182914733887, 0.7026888132095337, -9.662591934204102, -4.247488021850586, -6.407856464385986], [-1.084040880203247, 13.451009750366211, -9.38176155090332, -0.19625821709632874, -7.777856349945068, -7.375068187713623, -1.4222885370254517, -15.8223295211792, -6.936805248260498, -8.004849433898926]], "p06_uncentered_smooth__outputs": [[-6.371960639953613, -6.0915608406066895, -7.49198055267334, -5.0038933753967285, -3.6352663040161133, 2.3970654010772705, -5.155152797698975, 3.9090261459350586, 0.6564248204231262, -0.43562495708465576], [-5.899860382080078, -4.857316017150879, -6.004075050354004, -3.0166969299316406, -2.9835495948791504, 2.149728298187256, -4.06904411315918, 3.7658801078796387, -0.5357650518417358, -0.2991821765899658], [0.7884566187858582, -1.504564881324768, -2.4004452228546143, 4.445057392120361, -3.111647129058838, -5.0634765625, 1.1784685850143433, -9.160212516784668, -4.4290771484375, -6.829565525054932], [-0.17976514995098114, 9.171658515930176, -5.649711608886719, 4.264327526092529, -7.419450283050537, -6.6053571701049805, -1.403842806816101, -17.875293731689453, -8.53331184387207, -7.395057678222656]], "p02_angular_local__outputs": [[-5.776276588439941, -4.951087951660156, -7.372550964355469, -5.004762649536133, -2.9596643447875977, 2.749556541442871, -4.646489143371582, 3.5394837856292725, 0.62460857629776, -0.4404234290122986], [-5.322320461273193, -3.682375431060791, -5.523900032043457, -3.188183307647705, -2.1078147888183594, 2.3255772590637207, -3.240692377090454, 3.15254545211792, -0.30537015199661255, -0.3703056275844574], [0.6844931244850159, -1.931378722190857, -1.2867637872695923, 4.376194477081299, -2.5300252437591553, -5.262128829956055, 1.5090750455856323, -8.841949462890625, -4.75567102432251, -6.369879722595215], [-1.2892420291900635, 10.15837574005127, -5.902735710144043, 3.873101234436035, -7.622550964355469, -6.23173713684082, -1.8494062423706055, -17.55278968811035, -7.507017612457275, -8.747716903686523]], "p04_angular_multiscale__outputs": [[-6.731389045715332, -5.917840480804443, -7.071650505065918, -4.948386192321777, -3.8223862648010254, 2.3377060890197754, -5.012001037597656, 3.547865390777588, 1.5163105726242065, -0.6309468746185303], [-6.2034430503845215, -4.504849910736084, -5.420882225036621, -3.075085163116455, -3.0147457122802734, 1.9094362258911133, -3.6349287033081055, 3.1581382751464844, 0.40151989459991455, -0.5046722888946533],
... [515 more characters in messages.jsonl]
~~~~

### Step 46: Astra

Continuing with the next planned batch.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[14,125,128,104]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[3.4050862789154053, -3.31185245513916, -2.168356418609619, 2.7219913005828857, -5.857115268707275, -3.939924716949463, 1.3293890953063965, -10.591573715209961, -2.956540822982788, -6.618173122406006], [4.877234935760498, -3.1278223991394043, -0.8078799843788147, -0.3499472439289093, -3.0806050300598145, -6.644164562225342, 2.808809995651245, -10.360841751098633, -2.0557336807250977, -8.352395057678223], [-3.5101330280303955, -11.166650772094727, -3.9299511909484863, -10.799532890319824, -2.277738571166992, 7.382114410400391, -4.201074600219727, -1.6052687168121338, -2.135741710662842, -7.741401672363281], [-0.6615793108940125, -5.541493892669678, -6.950324058532715, -7.9546427726745605, -14.874157905578613, 7.421318054199219, -4.667069911956787, -4.891981601715088, -8.609054565429688, -0.572166919708252]], "p06_uncentered_smooth__outputs": [[3.8764307498931885, -3.054427146911621, -2.29813814163208, 2.583012342453003, -5.389893054962158, -4.113779544830322, 1.8916820287704468, -11.39413833618164, -3.0716817378997803, -7.899345874786377], [4.19938850402832, -2.7997288703918457, -0.596309244632721, 0.3074648678302765, -3.3948731422424316, -5.480151176452637, 2.237556219100952, -10.45988655090332, -1.5659960508346558, -8.275303840637207], [-1.8951157331466675, -8.903572082519531, -4.880371570587158, -7.630626678466797, -1.455530047416687, 5.279237270355225, -2.706585168838501, -4.018429279327393, -1.141841173171997, -8.362471580505371], [-1.2905858755111694, -4.44432258605957, -8.180171966552734, -5.905226707458496, -10.110615730285645, 6.393548965454102, -3.6599960327148438, -4.008215427398682, -8.40123462677002, 1.0683488845825195]], "p02_angular_local__outputs": [[3.9613101482391357, -3.160285472869873, -1.4425185918807983, 2.499704599380493, -5.659068584442139, -3.7257213592529297, 2.137319326400757, -11.410588264465332, -3.2913053035736084, -7.445624828338623], [4.8192901611328125, -4.186763763427734, 0.5105990171432495, 0.011491604149341583, -3.2635369300842285, -5.026690483093262, 2.548112154006958, -11.348960876464844, -1.6291224956512451, -8.284191131591797], [-1.002895712852478, -8.103571891784668, -4.389256000518799, -7.82745885848999, -0.5473699569702148, 5.384582042694092, -1.1344547271728516, -4.682604789733887, -0.9105352759361267, -8.283961296081543], [-0.1974835842847824, -3.484067916870117, -6.715970516204834, -5.327663898468018, -9.566018104553223, 5.745090961456299, -2.535383462905884, -5.6295857429504395, -6.585080146789551, 0.5512902736663818]], "p04_angular_multiscale__outputs": [[4.1735639572143555, -3.652956962585449, -1.683022141456604, 2.394169807434082, -5.103734970092773, -4.17729377746582, 2.2960164546966553, -11.609596252441406, -3.4280810356140137, -7.811811923980713], [4.779176712036133, -4.293884754180908, 0.4045199751853943, -0.10523876547813416, -2.934948682785034, -5.302680015563965, 2.675062417984009, -11.119373321533203, -1.8787107467651367, -8.
... [534 more characters in messages.jsonl]
~~~~

### Step 47: Astra

Continuing the fixed comparison.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[135,101,16,133]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-9.250444412231445, -5.290269374847412, -5.883692741394043, -9.345831871032715, -5.3373122215271, 3.8848748207092285, -6.254619121551514, 8.40603256225586, -5.2145233154296875, -0.6666692495346069], [0.7311201691627502, -2.9058613777160645, -0.8928700089454651, 5.19751501083374, -0.7461937665939331, -6.205012798309326, 0.3389018774032593, -8.03076457977295, -3.2498555183410645, -5.320634841918945], [-3.1609315872192383, -10.793341636657715, -14.647642135620117, -22.26422882080078, -10.389725685119629, 14.173140525817871, -7.321821689605713, -6.795301914215088, -12.324070930480957, -0.5754621028900146], [-1.779125690460205, 16.530609130859375, -10.46548080444336, -2.4274590015411377, -6.695131778717041, -8.027487754821777, -2.031276226043701, -15.055695533752441, -7.8300628662109375, -8.631636619567871]], "p06_uncentered_smooth__outputs": [[-7.594799995422363, -5.244984149932861, -7.708495140075684, -5.509228706359863, -3.1961023807525635, 4.140656471252441, -6.443976879119873, 3.6951003074645996, -4.22607421875, 0.28499820828437805], [1.0809133052825928, -1.5551800727844238, -1.7955411672592163, 3.1486294269561768, -2.0873968601226807, -5.904014587402344, 1.5835585594177246, -7.970010280609131, -2.6505703926086426, -6.5348920822143555], [-2.6466481685638428, -10.95765495300293, -14.23984146118164, -21.02253532409668, -9.80376148223877, 14.797929763793945, -9.164177894592285, -4.395421504974365, -13.6226806640625, 0.06170819699764252], [-1.3037137985229492, 11.156115531921387, -5.978625297546387, 4.1157331466674805, -7.414957046508789, -7.392267227172852, -2.120190143585205, -19.199487686157227, -9.305224418640137, -8.260113716125488]], "p02_angular_local__outputs": [[-6.8808441162109375, -3.7944788932800293, -7.261152267456055, -5.471985340118408, -2.2311601638793945, 4.479438304901123, -5.327923774719238, 3.2464654445648193, -4.049825191497803, 0.23562413454055786], [1.1136142015457153, -2.22241473197937, -0.5538701415061951, 3.1889708042144775, -1.5247747898101807, -6.4171037673950195, 2.0598459243774414, -7.878084659576416, -3.2693932056427, -5.866029262542725], [-2.378471851348877, -10.828975677490234, -12.950566291809082, -20.891277313232422, -8.806231498718262, 13.882121086120605, -7.273014545440674, -5.215538501739502, -12.814919471740723, 0.6117129325866699], [-2.7404439449310303, 12.43441104888916, -6.103020668029785, 3.477073907852173, -7.477274417877197, -7.4198784828186035, -2.600555896759033, -19.188270568847656, -8.209883689880371, -10.107433319091797]], "p04_angular_multiscale__outputs": [[-7.867518901824951, -4.475851535797119, -6.988853931427002, -5.420896053314209, -3.23040771484375, 3.805527687072754, -6.0720391273498535, 3.1956372261047363, -3.0010249614715576, 0.346944659948349], [1.0075206756591797, -2.5742743015289307, -0.7177964448928833, 3.3938519954681396, -1.2845250368118286, -6.516341209411621, 2.0406033992767334, -8.073260307312012, -3.4178366661071777
... [543 more characters in messages.jsonl]
~~~~

### Step 48: Astra

Continuing with the next four inputs.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[17,74,145,166]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[0.13328738510608673, -8.247841835021973, -1.7366615533828735, -7.091251373291016, -2.1963348388671875, -0.23918230831623077, -0.4721757769584656, -6.289708137512207, 7.278850555419922, -10.213329315185547], [4.621198654174805, -7.359097003936768, -0.5278183221817017, -2.400240659713745, -0.19201970100402832, -12.240378379821777, 7.456167221069336, -14.680482864379883, -2.898844003677368, -13.44200611114502], [-3.1045773029327393, -8.025073051452637, -2.7268121242523193, -5.15857458114624, -4.377060413360596, -3.7576241493225098, -2.2016406059265137, 2.618089199066162, 4.561800003051758, 0.027719318866729736], [-1.6869367361068726, -5.326919078826904, -1.1682466268539429, -6.073393821716309, -4.520852088928223, 1.0190373659133911, -2.7689948081970215, -0.6035796403884888, 4.14926815032959, -3.2916271686553955]], "p06_uncentered_smooth__outputs": [[1.6768361330032349, -5.9869513511657715, -0.7706583142280579, -4.40873384475708, 0.10118318349123001, 0.43767058849334717, 0.4742792844772339, -5.844340801239014, 5.009995937347412, -9.253111839294434], [3.496065139770508, -6.984020709991455, 0.19290566444396973, -0.552786111831665, -2.8262529373168945, -9.85462760925293, 4.570656776428223, -13.503301620483398, -1.7015141248703003, -13.319648742675781], [-3.2440898418426514, -5.75781774520874, -3.850783586502075, -3.386146306991577, -3.3190677165985107, -2.10783052444458, -1.3762972354888916, 2.838999032974243, 4.389998435974121, -0.5854779481887817], [-0.25800755620002747, -3.3070831298828125, -2.5171422958374023, -3.78676176071167, -0.794778048992157, 1.461151123046875, -1.6282191276550293, -1.6218430995941162, 4.323861598968506, -3.9519400596618652]], "p02_angular_local__outputs": [[2.479421854019165, -6.341660499572754, -0.9013368487358093, -4.98711633682251, 0.19437909126281738, 0.3238247036933899, 1.2945616245269775, -6.804788112640381, 4.955443382263184, -9.249323844909668], [4.820985794067383, -8.580513954162598, 1.9339758157730103, -0.746558427810669, -1.8191475868225098, -9.077934265136719, 6.254091739654541, -13.188724517822266, -2.15228271484375, -12.737666130065918], [-2.7990005016326904, -5.049073696136475, -2.8737528324127197, -3.4620234966278076, -1.8575352430343628, -2.4587557315826416, -0.295705109834671, 1.9420775175094604, 4.4093804359436035, -0.6454769372940063], [0.2246086150407791, -3.3643016815185547, -2.45326828956604, -4.0951151847839355, -0.7136381268501282, 1.369705319404602, -1.1934674978256226, -2.5338568687438965, 4.326019763946533, -4.277591228485107]], "p04_angular_multiscale__outputs": [[2.149625301361084, -6.910935878753662, -0.4466409683227539, -4.94931173324585, -0.01563512533903122, 0.27064698934555054, 1.1233421564102173, -7.1585774421691895, 5.3642072677612305, -9.709732055664062], [4.869965553283691, -8.390951156616211, 2.046388626098633, -0.7004193067550659, -1.984679102897644, -8.88951301574707, 5.903558254241943, -13.182907104492188, -2.38843441
... [554 more characters in messages.jsonl]
~~~~

### Step 49: Astra

Continuing the fixed finalist comparison.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[53,80,12,154]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-7.375065803527832, -5.264928340911865, -6.065037727355957, -8.221566200256348, -5.294912338256836, 2.3151159286499023, -5.579570293426514, 6.980842113494873, -3.8665030002593994, 1.6355059146881104], [-2.957359790802002, -5.518138408660889, 3.0008232593536377, -8.42792797088623, 7.405170917510986, -12.675883293151855, 2.2173893451690674, -13.857078552246094, -8.22988224029541, -9.199743270874023], [3.951981782913208, -3.635496139526367, -0.8516365885734558, -1.5127708911895752, -0.9144729971885681, -5.793848991394043, 1.6708580255508423, -8.30491828918457, 1.2154616117477417, -8.726679801940918], [0.11500339210033417, -7.745893955230713, 1.360122799873352, -1.8833948373794556, 1.7510241270065308, -10.856230735778809, 7.227323055267334, -10.135774612426758, -4.196576118469238, -9.622525215148926]], "p06_uncentered_smooth__outputs": [[-6.48189640045166, -5.631759166717529, -7.793818950653076, -5.913089275360107, -4.233720779418945, 2.3382644653320312, -5.650307655334473, 3.8393375873565674, -2.8403878211975098, 1.468570351600647], [-5.210561275482178, -2.999138832092285, 3.4760448932647705, -7.476316452026367, 3.5976221561431885, -11.79453182220459, -1.639808177947998, -12.982983589172363, -5.429685592651367, -11.496286392211914], [2.8458669185638428, -3.328322410583496, -0.3284909725189209, -0.2497379332780838, -1.9508496522903442, -2.7470273971557617, 2.088122606277466, -6.955949306488037, 0.2651403546333313, -7.118231773376465], [-2.114366292953491, -7.263443946838379, 0.5710013508796692, -0.8089425563812256, -0.20446893572807312, -10.72641372680664, 3.2889435291290283, -10.605138778686523, -3.065039873123169, -11.703713417053223]], "p02_angular_local__outputs": [[-6.088624954223633, -4.24827766418457, -7.183196067810059, -5.6897664070129395, -3.0514636039733887, 2.7122597694396973, -4.566832542419434, 3.3486099243164062, -2.491765260696411, 1.4249216318130493], [-1.8321738243103027, -5.760519504547119, 4.831725120544434, -6.829288959503174, 6.416802883148193, -10.4115571975708, 0.5837610960006714, -13.456892013549805, -6.974203586578369, -8.843280792236328], [3.2870936393737793, -4.5666375160217285, 0.6145045161247253, -0.7279764413833618, -1.7109854221343994, -2.946192741394043, 2.270402669906616, -7.988169193267822, 0.35814499855041504, -7.56477165222168], [0.5142689943313599, -7.754108905792236, 1.4417989253997803, -0.5417307615280151, 1.9001227617263794, -9.823639869689941, 6.442409992218018, -10.431985855102539, -4.453713417053223, -10.311553001403809]], "p04_angular_multiscale__outputs": [[-6.762622356414795, -4.733436107635498, -6.992498397827148, -5.642463684082031, -4.059130668640137, 2.154954671859741, -4.981788635253906, 3.347398281097412, -1.7652641534805298, 1.5401824712753296], [-2.3800461292266846, -5.186560153961182, 5.092474937438965, -6.885116100311279, 5.115843296051025, -10.927848815917969, 0.5611276030540466, -13.57829475402832, -6.575906276702881, -8.83567
... [528 more characters in messages.jsonl]
~~~~

### Step 50: Astra

Continuing with the next planned batch.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[63,179,18,122]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-1.4940998554229736, -4.4712233543396, 0.240047886967659, -0.47447511553764343, 2.62373685836792, -10.966517448425293, 5.386918544769287, -8.297106742858887, -4.187981128692627, -8.093171119689941], [-2.5932347774505615, -2.834413528442383, 0.25746095180511475, 1.5578513145446777, 2.927528142929077, -4.008998394012451, -0.4351560175418854, -3.3903098106384277, -1.563239336013794, -4.942813873291016], [-1.4706884622573853, -5.513896465301514, 5.867555618286133, -5.8991875648498535, 1.301485538482666, -12.007134437561035, 1.8889740705490112, -13.585809707641602, -3.712249517440796, -7.4550395011901855], [-3.238553524017334, -4.951385974884033, 5.509507179260254, -8.432852745056152, 4.8338141441345215, -12.8274564743042, 2.6474967002868652, -15.974838256835938, -9.243985176086426, -9.170624732971191]], "p06_uncentered_smooth__outputs": [[-3.493377685546875, -4.431036472320557, 0.6147617697715759, -0.25982028245925903, 1.077789545059204, -9.337697982788086, 1.5408070087432861, -7.381048679351807, -3.0939865112304688, -8.739176750183105], [-3.5470073223114014, -1.4963124990463257, -0.28694260120391846, 1.8562121391296387, 1.883088231086731, -3.6617088317871094, -0.42517080903053284, -1.0256788730621338, -0.2675187587738037, -4.679555416107178], [-2.3652451038360596, -1.3318449258804321, 2.602785348892212, -4.9776153564453125, 1.6000229120254517, -11.437159538269043, -0.06919216364622116, -10.744397163391113, -3.5877676010131836, -8.784590721130371], [-5.524017810821533, -3.233659029006958, 4.207684516906738, -8.741242408752441, 2.476386785507202, -13.60830020904541, -0.7488147616386414, -15.503894805908203, -8.451520919799805, -12.040133476257324]], "p02_angular_local__outputs": [[-0.6438573598861694, -5.438574314117432, 1.4251943826675415, 0.4880264699459076, 2.7596826553344727, -8.415675163269043, 4.078076362609863, -7.7677412033081055, -4.21280574798584, -7.43811559677124], [-2.7548351287841797, -2.2899532318115234, 0.16900090873241425, 1.58745276927948, 2.6100029945373535, -4.115115165710449, 0.6923722624778748, -2.47467041015625, -1.2801955938339233, -4.622684478759766], [0.8116400241851807, -3.699537992477417, 4.057145595550537, -4.585655212402344, 3.653620958328247, -10.303574562072754, 1.0629432201385498, -11.666282653808594, -4.489538669586182, -6.047635078430176], [-1.3941608667373657, -5.487539768218994, 5.924766540527344, -7.3859477043151855, 5.788270473480225, -12.36071491241455, 1.7516871690750122, -15.43838119506836, -10.18484878540039, -7.6670026779174805]], "p04_angular_multiscale__outputs": [[-1.0182504653930664, -5.581343173980713, 2.0682594776153564, 0.2619180977344513, 2.2927486896514893, -8.819299697875977, 3.3482229709625244, -7.951843738555908, -3.6238298416137695, -7.759273052215576], [-3.3279519081115723, -2.7280187606811523, 0.20078319311141968, 1.8840501308441162, 2.109806537628174, -4.296252250671387, 0.2812547981739044, -2.6667771339416504, -0.599857211112
... [541 more characters in messages.jsonl]
~~~~

### Step 51: Astra

Continuing the fixed comparison.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[28,162,3,143]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-6.582415580749512, -7.111395359039307, -12.780794143676758, -15.26901912689209, -11.066771507263184, -2.2654600143432617, -5.963318824768066, 3.096963882446289, -9.526030540466309, 11.082477569580078], [5.350221633911133, -9.970572471618652, 2.517652988433838, 2.1766855716705322, -2.2256107330322266, -9.0888090133667, 3.9676904678344727, -16.157011032104492, -3.0024406909942627, -15.007319450378418], [-1.5620627403259277, -6.074831962585449, 1.0787163972854614, -0.2337346225976944, 2.786839008331299, -10.80838680267334, 4.474410057067871, -8.805267333984375, -3.8606667518615723, -8.69191837310791], [-0.9188154339790344, -4.777369022369385, -1.463316559791565, -4.335019588470459, -3.3439550399780273, -4.018760681152344, 0.858970582485199, -0.6172138452529907, 7.358817100524902, -2.4280760288238525]], "p06_uncentered_smooth__outputs": [[-6.596478462219238, -9.193007469177246, -13.01358699798584, -16.023052215576172, -11.977485656738281, -0.11259064078330994, -7.4150872230529785, 4.285461902618408, -10.333586692810059, 9.388115882873535], [3.4756414890289307, -7.788240909576416, -0.6993443369865417, 1.2552149295806885, -2.831380605697632, -10.542535781860352, 5.302500247955322, -15.050516128540039, -2.287959337234497, -14.999290466308594], [-3.074768543243408, -4.5895161628723145, 0.5300039052963257, -0.01969299092888832, 1.1184167861938477, -9.722529411315918, 1.807373285293579, -7.9277729988098145, -2.9614086151123047, -9.431923866271973], [0.3887605369091034, -4.911619663238525, -1.5181108713150024, -3.520942211151123, -1.3362367153167725, -3.043161392211914, 0.268602192401886, -0.020909316837787628, 6.329588413238525, -2.4721386432647705]], "p02_angular_local__outputs": [[-6.713790416717529, -8.191821098327637, -11.728372573852539, -16.058956146240234, -10.599590301513672, -1.8085414171218872, -6.235959529876709, 3.2437491416931152, -9.442380905151367, 10.983086585998535], [4.421412944793701, -8.904162406921387, 1.2786253690719604, 1.0817769765853882, -2.0777010917663574, -10.331843376159668, 6.77923059463501, -14.74327278137207, -3.2704436779022217, -14.707218170166016], [-0.39103811979293823, -5.599246501922607, 1.5344616174697876, 0.6726553440093994, 2.681452751159668, -8.869132041931152, 4.192187786102295, -8.355813980102539, -4.194052696228027, -8.052999496459961], [0.8279693722724915, -5.469150066375732, -1.2260836362838745, -3.892929792404175, -0.8414595723152161, -3.542896032333374, 0.8168285489082336, -1.2146592140197754, 6.24879264831543, -2.9249801635742188]], "p04_angular_multiscale__outputs": [[-6.5107622146606445, -8.324286460876465, -11.727611541748047, -15.681147575378418, -10.936883926391602, -1.5506824254989624, -6.224267482757568, 3.5653910636901855, -10.426986694335938, 10.401395797729492], [4.317712783813477, -9.112969398498535, 1.1233245134353638, 1.2312042713165283, -2.045567035675049, -10.183367729187012, 6.5315937995910645, -14.936830520629883, -3.158164
... [551 more characters in messages.jsonl]
~~~~

### Step 52: Astra

Continuing with the next planned batch.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[95,23,8,96]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-2.956460952758789, -7.619157314300537, -1.5156378746032715, -4.562214374542236, -1.6192301511764526, 0.676483690738678, -1.1096562147140503, -1.7934701442718506, 2.272369384765625, -5.954432010650635], [-5.493321418762207, -6.2626261711120605, -5.497426986694336, -6.8916497230529785, -5.301803112030029, -2.288546323776245, -3.3221254348754883, 6.405202865600586, -2.4701952934265137, 3.0631942749023438], [1.0155558586120605, -7.643137454986572, 6.4607319831848145, -1.228066086769104, -0.39460164308547974, -11.031622886657715, 1.5058006048202515, -17.748994827270508, -8.93421459197998, -10.877532958984375], [-0.9179390072822571, -6.107183933258057, 2.9971189498901367, -3.018242120742798, 2.0245208740234375, -6.620363235473633, 2.7327139377593994, -7.420084476470947, -2.0126898288726807, -5.819413661956787]], "p06_uncentered_smooth__outputs": [[-1.7290929555892944, -5.27584981918335, -2.3882265090942383, -2.869072675704956, -0.3852396607398987, 1.176335334777832, -1.0779248476028442, -1.3506468534469604, 1.819157600402832, -4.995512962341309], [-6.04454231262207, -6.087790012359619, -7.310831069946289, -5.668449401855469, -6.307570934295654, -0.3966723680496216, -3.8550193309783936, 4.717790126800537, -2.0685038566589355, 2.9533298015594482], [-0.5697638392448425, -3.1059823036193848, 1.3640310764312744, -1.033627986907959, -1.71598219871521, -12.90559196472168, 2.5647923946380615, -16.103391647338867, -7.8618621826171875, -12.242082595825195], [-1.7550204992294312, -3.4674367904663086, 1.0551725625991821, -1.6417568922042847, 0.7498714923858643, -6.609354496002197, 1.4490938186645508, -7.038558483123779, -2.1852385997772217, -7.309967041015625]], "p02_angular_local__outputs": [[-0.7654284834861755, -5.652516841888428, -1.6924270391464233, -3.3634257316589355, 0.8564465045928955, 0.14201746881008148, 0.8579633235931396, -2.781214952468872, 1.5528645515441895, -5.212404727935791], [-5.916083335876465, -4.477912425994873, -6.494660377502441, -5.222616672515869, -4.910394191741943, -0.8789056539535522, -2.7894442081451416, 4.230425834655762, -1.787160873413086, 3.6507816314697266], [2.423483371734619, -4.7164387702941895, 3.441542387008667, 0.21653416752815247, 0.7526390552520752, -11.272643089294434, 3.7489144802093506, -14.947043418884277, -8.487106323242188, -9.404911041259766], [0.5840113759040833, -5.051659107208252, 1.883048415184021, -1.6472690105438232, 2.249345302581787, -6.01420259475708, 3.3341996669769287, -8.001147270202637, -2.9367244243621826, -6.408912181854248]], "p04_angular_multiscale__outputs": [[-1.499131202697754, -6.324878692626953, -1.2225896120071411, -3.1247520446777344, 0.05514941364526749, -0.22126443684101105, 0.17633980512619019, -3.132640838623047, 2.389671564102173, -5.786265850067139], [-6.030488967895508, -4.6947479248046875, -6.465766429901123, -5.111422538757324, -5.502491474151611, -1.0170592069625854, -3.082347869873047, 4.153171062469482, -2.04139
... [551 more characters in messages.jsonl]
~~~~

### Step 53: Astra

Continuing the fixed finalist comparison.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[27,6,142,44]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-5.523540496826172, -6.687952995300293, -10.217206954956055, -14.729401588439941, -11.405229568481445, 1.6450001001358032, -5.918361186981201, 1.626007080078125, -9.33597183227539, 9.906760215759277], [-0.944934606552124, 8.802074432373047, -3.956312417984009, 1.6629319190979004, -5.950280666351318, -4.9821062088012695, -1.2136813402175903, -13.501396179199219, -6.022317409515381, -6.241548538208008], [-0.07911764085292816, -7.715576648712158, 5.738541603088379, -5.53290319442749, 4.8077569007873535, -11.351811408996582, 1.5475492477416992, -12.382843971252441, -6.614543437957764, -7.581677436828613], [-2.8731415271759033, -5.848987102508545, 2.1163809299468994, -5.95776891708374, 6.10110330581665, -11.115893363952637, 3.3997626304626465, -11.855918884277344, -8.53999137878418, -8.934388160705566]], "p06_uncentered_smooth__outputs": [[-4.921090126037598, -6.793849468231201, -10.206748962402344, -13.284971237182617, -9.134119987487793, 1.8157871961593628, -6.558396816253662, 1.4864778518676758, -11.009419441223145, 7.5930256843566895], [-0.42487290501594543, 5.7061076164245605, -3.6298370361328125, 3.5923285484313965, -4.837260723114014, -4.802232265472412, -0.5419138073921204, -11.833127975463867, -6.630796909332275, -5.130654335021973], [-3.726501941680908, -2.6817409992218018, 3.195241689682007, -5.5294013023376465, 1.576704502105713, -12.307156562805176, 0.3710116147994995, -12.931608200073242, -5.929637908935547, -10.790510177612305], [-5.244268894195557, -4.599113941192627, 2.4924869537353516, -5.1490702629089355, 2.654967784881592, -9.40995979309082, -0.23719008266925812, -11.017908096313477, -6.524539947509766, -10.26085376739502]], "p02_angular_local__outputs": [[-4.672050476074219, -4.945645809173584, -8.78248119354248, -12.53109073638916, -7.5628342628479, 0.24549980461597443, -4.9662861824035645, 0.4263015687465668, -9.130817413330078, 9.139213562011719], [-0.8710684776306152, 5.512269496917725, -3.376784086227417, 3.5443174839019775, -4.861575603485107, -4.426730632781982, -0.7794790863990784, -11.709137916564941, -6.411431789398193, -5.2351789474487305], [-0.18753297626972198, -5.238070011138916, 4.91973352432251, -4.799862861633301, 4.392314434051514, -11.449501991271973, 2.627922296524048, -13.271005630493164, -7.545596122741699, -7.43478536605835], [-2.0150604248046875, -6.300419807434082, 3.1829679012298584, -4.401768684387207, 5.30930757522583, -8.277715682983398, 2.7982468605041504, -10.889413833618164, -7.893796443939209, -7.67268705368042]], "p04_angular_multiscale__outputs": [[-4.7051286697387695, -5.123570919036865, -8.945008277893066, -12.065890312194824, -7.621903896331787, 0.5926103591918945, -5.047140598297119, 0.8274840116500854, -10.133121490478516, 8.626702308654785], [-0.32159021496772766, 5.312418460845947, -3.1702330112457275, 3.4537625312805176, -4.589150428771973, -4.948403358459473, -0.41724255681037903, -11.885110855102539, -7.148189544677734, 
... [535 more characters in messages.jsonl]
~~~~

### Step 54: Astra

Continuing with the penultimate batch.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[36,194,99,129]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[2.952228307723999, -6.6725850105285645, -1.905117392539978, 0.06152765452861786, 0.3468194007873535, -10.716148376464844, 6.067942142486572, -12.247066497802734, -2.103006362915039, -10.841530799865723], [0.7101848721504211, -5.492215156555176, 4.398860931396484, -2.817838668823242, 0.5013183951377869, -9.631194114685059, 0.8915762305259705, -13.189445495605469, -3.7580442428588867, -6.29315710067749], [-3.112008571624756, -6.087973117828369, -9.684980392456055, -10.937775611877441, -7.275868892669678, 1.6998730897903442, -4.6459879875183105, 0.454215943813324, -4.820319652557373, 5.509897232055664], [-2.914334774017334, -4.396442890167236, -11.044219970703125, -11.649934768676758, -11.597329139709473, 5.467944622039795, -5.59991979598999, -2.313385248184204, -7.670750141143799, 5.703525066375732]], "p06_uncentered_smooth__outputs": [[2.337263822555542, -5.917625904083252, -0.44280683994293213, 0.6588542461395264, -2.2035017013549805, -8.435956954956055, 3.817779541015625, -10.65573501586914, -1.2726727724075317, -10.803202629089355], [-0.5391614437103271, -0.18051473796367645, 1.2537339925765991, -2.163167953491211, 0.1863904595375061, -9.958675384521484, 0.8580603003501892, -9.981826782226562, -3.7463183403015137, -7.886756896972656], [-3.653315782546997, -6.727677822113037, -9.647565841674805, -11.020123481750488, -8.338201522827148, 2.8571529388427734, -5.494772434234619, 2.5555834770202637, -5.650887966156006, 4.991466999053955], [-1.8757014274597168, -3.9144976139068604, -9.619521141052246, -9.872536659240723, -9.529786109924316, 4.792886734008789, -5.054201602935791, -1.126670479774475, -7.434494495391846, 5.080723762512207]], "p02_angular_local__outputs": [[3.4281442165374756, -7.5232062339782715, 1.3218059539794922, 0.24198612570762634, -1.269239068031311, -8.270796775817871, 5.419083118438721, -10.649124145507812, -2.068901777267456, -10.50980281829834], [1.8420555591583252, -2.918478488922119, 3.1601412296295166, -2.1162118911743164, 1.9124077558517456, -9.203606605529785, 1.4605650901794434, -11.233665466308594, -4.215498924255371, -6.25993013381958], [-3.685559034347534, -5.9812750816345215, -8.625553131103516, -10.862959861755371, -7.129424095153809, 1.9863022565841675, -4.201986312866211, 1.6253576278686523, -5.08001708984375, 5.537755012512207], [-1.4978811740875244, -3.426534414291382, -8.556842803955078, -9.729789733886719, -9.131041526794434, 4.420695781707764, -4.307924747467041, -2.07631254196167, -6.247377872467041, 5.251755237579346]], "p04_angular_multiscale__outputs": [[3.432852029800415, -7.506040573120117, 1.5226384401321411, 0.3327515423297882, -1.4372425079345703, -7.933824062347412, 5.069366931915283, -10.606279373168945, -2.0854945182800293, -10.408949851989746], [1.4592015743255615, -2.9557223320007324, 3.1317012310028076, -1.7711052894592285, 1.762511134147644, -9.190167427062988, 1.934818148612976, -10.533132553100586, -4.420872211456299, -6.09305
... [526 more characters in messages.jsonl]
~~~~

### Step 55: Astra

This is the final planned EXECUTE comparison.

```execute
{"networks":["source","/work/p06_uncentered_smooth.npz","/work/p02_angular_local.npz","/work/p04_angular_multiscale.npz"],"inputs":{"set":"practice","index":[174,54,139,42]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-1.8003323078155518, -10.581284523010254, -8.005138397216797, -10.3858003616333, -6.621205806732178, 9.372700691223145, -3.9564759731292725, -3.028031826019287, -3.706446886062622, -5.69016695022583], [-2.7073745727539062, -7.481674671173096, -1.7918514013290405, -4.646017551422119, -1.8725215196609497, 1.8838711977005005, -1.5290813446044922, 0.4693380892276764, 2.5876541137695312, -7.905145168304443], [-0.15882901847362518, -10.096512794494629, -2.108001470565796, -7.343120098114014, -0.2543191909790039, -7.34155797958374, -2.833240509033203, -8.927995681762695, 10.30494499206543, -11.447123527526855], [-9.380647659301758, -5.347823619842529, -6.1483635902404785, -8.539727210998535, -5.278625011444092, 2.998962640762329, -6.42495584487915, 9.177505493164062, -5.006595611572266, 0.0579424649477005]], "p06_uncentered_smooth__outputs": [[-1.101571798324585, -9.706092834472656, -7.678210258483887, -10.37509822845459, -5.300826549530029, 8.492913246154785, -3.309776544570923, -2.408388137817383, -4.5274152755737305, -4.811553955078125], [-1.37125825881958, -4.689524173736572, -1.6680465936660767, -1.7880256175994873, 0.614264190196991, 0.5957968235015869, -0.8295437693595886, -2.1152966022491455, 3.9763717651367188, -6.831437110900879], [0.9029219746589661, -7.39996862411499, -1.699108362197876, -5.873919486999512, 0.5242711901664734, -2.4305970668792725, -1.0465279817581177, -4.414583206176758, 9.905747413635254, -8.187030792236328], [-8.015607833862305, -4.794200420379639, -7.543398380279541, -4.201535701751709, -3.421138286590576, 3.457897901535034, -5.966663360595703, 4.483036518096924, -3.688138246536255, 0.5177872180938721]], "p02_angular_local__outputs": [[-0.6488829255104065, -8.79691219329834, -6.945980548858643, -10.265843391418457, -4.483827114105225, 7.919222831726074, -1.671348214149475, -3.6662545204162598, -3.5108916759490967, -5.025544166564941], [-0.7255904078483582, -4.947906494140625, -1.6897143125534058, -2.4175374507904053, 0.9098429083824158, 0.423328161239624, 0.18613599240779877, -3.0411646366119385, 3.4640703201293945, -7.06471586227417], [1.447771430015564, -7.520146369934082, -1.462661862373352, -6.37590217590332, 1.3227108716964722, -3.020329236984253, -0.29569199681282043, -5.682041168212891, 9.259517669677734, -8.167128562927246], [-7.232255935668945, -3.4223744869232178, -7.164853572845459, -4.23741340637207, -2.438479423522949, 3.848392963409424, -5.1245012283325195, 4.04946756362915, -3.4662017822265625, 0.3605784773826599]], "p04_angular_multiscale__outputs": [[-0.9629005789756775, -9.788538932800293, -6.83373498916626, -9.680352210998535, -5.17875337600708, 7.594018936157227, -2.417721748352051, -4.000523090362549, -3.2122304439544678, -5.580383777618408], [-1.2351248264312744, -5.636319160461426, -1.3017973899841309, -2.0724129676818848, 0.44841665029525757, 0.2043091505765915, -0.298702210187912, -3.2736716270446777, 4.344512462615967, -7.24516248
... [520 more characters in messages.jsonl]
~~~~

### Step 56: Astra

All comparisons are complete. I’ll aggregate the 144-input results and copy the best unchanged finalist to the submission file. Practice agreement does not establish held-out performance, and the accuracy-difference gate remains unmeasured.

```python
# WHY: Aggregate saved EXECUTE results and copy the best already-built finalist unchanged.
import numpy as np, json, shutil, hashlib

comparison=json.load(open("/work/comparison.json"))
names=[r["name"] for r in comparison["finalists"]]
initial=np.load("/work/initial_outputs.npz")
all_outputs={}
for name in ["source"]+names:
    pieces=[initial[name]]
    for p in range(21,51):
        pieces.append(np.load(f"/work/pass_{p}.npz")[name+"__outputs"])
    all_outputs[name]=np.concatenate(pieces,axis=0)

t=all_outputs["source"]
tc=t-t.mean(axis=1,keepdims=True)
results=[]
for name in names:
    y=all_outputs[name]
    same=y.argmax(axis=1)==t.argmax(axis=1)
    k=int(same.sum()); n=len(same); ph=k/n; z=1.959963984540054
    den=1+z*z/n
    mid=(ph+z*z/(2*n))/den
    half=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    rmse=float(np.sqrt(np.mean(((y-y.mean(axis=1,keepdims=True))-tc)**2)))
    row={"name":name,"matches":k,"n":n,"agreement":ph,
         "practice_Wilson95":[mid-half,mid+half],"centered_rmse":rmse,
         "additional_matches":int(same[24:].sum()),"additional_n":120}
    results.append(row)
    print(row)

ranked=sorted(results,key=lambda r:(-r["matches"],r["centered_rmse"]))
best=ranked[0]["name"]
src=f"/work/{best}.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
with np.load(dst) as a:
    for key in a.files:
        print(key,a[key].shape,a[key].dtype,"finite",bool(np.isfinite(a[key]).all()))
    print("Product rank",np.linalg.matrix_rank(a["A"]@a["B"]))
    print("Product singular values",np.linalg.svd(a["A"]@a["B"],compute_uv=False)[:8])
assert open(src,"rb").read()==open(dst,"rb").read()
print("SELECTED",best)
print("SHA256",hashlib.sha256(open(dst,"rb").read()).hexdigest())
json.dump({"results":results,"selected":best,
           "accuracy_difference":"not measurable: no labels supplied"},
          open("/work/final_comparison.json","w"),indent=2)
np.savez("/work/final_comparison_outputs.npz",**all_outputs)
```

> **Reviewer note on this step (code): allowed.** Selects and copies an already-built candidate unchanged.

**Test harness** (ran the program)

~~~~text
{'name': 'p06_uncentered_smooth', 'matches': 125, 'n': 144, 'agreement': 0.8680555555555556, 'practice_Wilson95': [np.float64(0.8031071380429962), np.float64(0.9138771290600463)], 'centered_rmse': 1.5933487983640984, 'additional_matches': 102, 'additional_n': 120}
{'name': 'p02_angular_local', 'matches': 127, 'n': 144, 'agreement': 0.8819444444444444, 'practice_Wilson95': [np.float64(0.8190685791541631), np.float64(0.9249716980282393)], 'centered_rmse': 1.3991463960958943, 'additional_matches': 106, 'additional_n': 120}
{'name': 'p04_angular_multiscale', 'matches': 127, 'n': 144, 'agreement': 0.8819444444444444, 'practice_Wilson95': [np.float64(0.8190685791541631), np.float64(0.9249716980282393)], 'centered_rmse': 1.4172415394301778, 'additional_matches': 106, 'additional_n': 120}
A (128, 6) float64 finite True
B (6, 128) float64 finite True
b2p (128,) float64 finite True
Product rank 6
Product singular values [3.22268847e+00 2.95040977e+00 2.56903671e+00 2.46289606e+00
 2.36700923e+00 2.25592502e+00 4.58473125e-16 4.05256192e-16]
SELECTED p02_angular_local
SHA256 1fcdaefe13a1fb3f5f25c6fd2b77cc6b94eaee57624a7c8ad63d8db0567f1307

[passes left 0 of 50; replies left 34 of 90; tool time used 98 s of 3600 s]
~~~~

### Step 57: Astra

The selected rank-six candidate agreed on 127/144 practice inputs (88.2%), below the requested agreement gate. The accuracy-difference gate could not be measured without labels. I’ll check the file format before submitting.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 33 of 90; tool time used 98 s of 3600 s]
~~~~

### Step 58: Astra

Submitting the weight-only, angular-metric rank-six replacement. Format check passed.

EXECUTE passes 4, 15, and 21–50 measured 88.2% practice agreement—below the requested gate. Held-out performance and accuracy difference remain unverified.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
