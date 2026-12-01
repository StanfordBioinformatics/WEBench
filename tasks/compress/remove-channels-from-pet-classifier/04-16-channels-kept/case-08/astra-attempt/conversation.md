# Conversation: Remove most channels from a pet-photo classifier (16 channels kept), case 08

| | |
|---|---|
| Task | [Remove most channels from a pet-photo classifier](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 15 |
| Test runs used | 1 of 50 |
| Thinking time | 27 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver folded BN6 into conv6 and modelled pre-activations as Gaussian, with a covariance metric chosen to match the stored BN variances. It expanded ReLU in Hermite coefficients and minimised, with L-BFGS, a weight-only coupled tensor objective: degree-1 to 16 powers of filter-direction Gram matrices, weighted by fc1 and an fc2-derived metric. It wrote the 16 directions and shifts back as conv6_w and conv6_b, took fc1_w from the closed-form readout C, and set fc1_b by matching the Gaussian ReLU mean.

**Rule check (followed the rules):** All computation was on weights and stored BN statistics, including an analytic weight-only tensor factorisation, and the only network run went through EXECUTE. The pass results were analysed after the answer was frozen and were not used to choose weights.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect weight structure and folded batch-normalisation parameters, without evaluating the network on inputs.
```python
# WHY: Inspect weight-only structure to identify a compression mechanism.
import numpy as np
from scipy.linalg import svdvals
print("Keys:", list(W.keys()))
for l in range(1,7):
    w=np.asarray(W[f"conv{l}_w"],dtype=np.float64)
    ga=np.asarray(W[f"bn{l}_gamma"],dtype=np.float64)
    be=np.asarray(W[f"bn{l}_beta"],dtype=np.float64)
    va=np.asarray(W[f"bn{l}_var"],dtype=np.float64)
    me=np.asarray(W[f"bn{l}_mean"],dtype=np.float64)
    b=np.asarray(W[f"conv{l}_b"],dtype=np.float64)
    sc=ga/np.sqrt(va+1e-5)
    fw=w*sc.reshape(-1,1,1,1)
    fb=be+sc*(b-me)
    print(l,"w norm",np.linalg.norm(w),"folded norm",np.linalg.norm(fw),
          "gamma range", (ga.min(),ga.max()),"beta",np.round(np.quantile(be,[0,.25,.5,.75,1]),3),
          "folded bias",np.round(np.quantile(fb,[0,.25,.5,.75,1]),3))
    if l==6:
        A=fw.reshape(128,-1)
        C=np.concatenate([A,fb[:,None]],axis=1)
        np.savez("/work/weights_analysis.npz",A=A,b=fb,F=np.array(W["fc1_w"],dtype=np.float64),c=np.array(W["fc1_b"],dtype=np.float64),
                 H=np.array(W["fc2_w"],dtype=np.float64),d=np.array(W["fc2_b"],dtype=np.float64))
        for name,M in [("conv6",A),("conv6 affine",C),("fc1",np.asarray(W["fc1_w"])),("fc2",np.asarray(W["fc2_w"]))]:
            s=svdvals(M)
            print(name,"sv",np.round(s[:40],5))
            print(name,"energy at k",[(k,float(np.sum(s[:k]**2)/np.sum(s**2))) for k in [8,12,16,24,32] if k<len(s)])
        N=C/np.linalg.norm(C,axis=1,keepdims=True)
        corr=N@N.T
        np.fill_diagonal(corr,-np.inf)
        print("nearest affine cosine quantiles",np.quantile(corr.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
```

> **Reviewer note on this step (code): allowed.** Folds the batch normalisation into the weights and takes SVDs and cosines of weight tensors only.

**Test harness** (ran the program)

~~~~text
Keys: ['conv1_w', 'conv1_b', 'bn1_gamma', 'bn1_beta', 'bn1_mean', 'bn1_var', 'conv2_w', 'conv2_b', 'bn2_gamma', 'bn2_beta', 'bn2_mean', 'bn2_var', 'conv3_w', 'conv3_b', 'bn3_gamma', 'bn3_beta', 'bn3_mean', 'bn3_var', 'conv4_w', 'conv4_b', 'bn4_gamma', 'bn4_beta', 'bn4_mean', 'bn4_var', 'conv5_w', 'conv5_b', 'bn5_gamma', 'bn5_beta', 'bn5_mean', 'bn5_var', 'conv6_w', 'conv6_b', 'bn6_gamma', 'bn6_beta', 'bn6_mean', 'bn6_var', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
1 w norm 4.66113390528431 folded norm 10.071205306204439 gamma range (np.float64(0.5516749620437622), np.float64(1.2880595922470093)) beta [-0.43  -0.247 -0.155 -0.085  0.149] folded bias [-0.614 -0.324 -0.131 -0.005  0.318]
2 w norm 13.675443629739327 folded norm 6.23805792153804 gamma range (np.float64(0.716989278793335), np.float64(1.27329683303833)) beta [-0.442 -0.319 -0.256 -0.2   -0.063] folded bias [-1.828  0.1    0.315  0.445  1.131]
3 w norm 19.570121360610248 folded norm 13.010376246356016 gamma range (np.float64(0.7457326650619507), np.float64(1.1793887615203857)) beta [-0.768 -0.49  -0.429 -0.36  -0.205] folded bias [-0.92   0.094  0.448  0.634  2.033]
4 w norm 13.029526811305086 folded norm 11.588305173153648 gamma range (np.float64(0.8052679896354675), np.float64(1.3108887672424316)) beta [-0.843 -0.438 -0.338 -0.263 -0.057] folded bias [-1.921 -0.689 -0.132  0.429  1.752]
5 w norm 21.002274884224967 folded norm 7.16519353765583 gamma range (np.float64(0.8250846266746521), np.float64(1.2299323081970215)) beta [-0.759 -0.403 -0.32  -0.255 -0.093] folded bias [-1.877 -0.509 -0.035  0.37   1.312]
6 w norm 21.169224914520203 folded norm 13.419365900927147 gamma range (np.float64(0.9618374109268188), np.float64(1.221709966659546)) beta [-0.261 -0.183 -0.147 -0.117 -0.045] folded bias [-2.041 -0.499 -0.007  0.494  2.01 ]
conv6 sv [4.25178 4.07153 3.78472 3.63389 3.36282 3.30759 2.99929 2.82258 2.60727
 2.46588 2.22857 2.10478 1.74136 1.64069 1.6288  1.51122 1.4366  1.37779
 1.30439 1.25591 1.2053  1.16602 1.10741 1.04991 1.0402  1.03076 1.01264
 0.96836 0.9601  0.91805 0.90269 0.88987 0.87386 0.85549 0.84492 0.80559
 0.799   0.75915 0.75318 0.74498]
conv6 energy at k [(8, 0.563061053975288), (12, 0.6867569664882739), (16, 0.7459585441772859), (24, 0.814716499044356), (32, 0.8562479030621017)]
conv6 affine sv [9.40279 4.22708 3.81223 3.77838 3.57756 3.34902 2.99929 2.93539 2.63973
 2.51096 2.37195 2.11209 1.82332 1.72087 1.64037 1.55363 1.45917 1.3779
 1.30525 1.26688 1.25335 1.17947 1.11349 1.1011  1.04182 1.03165 1.02589
 0.97331 0.96183 0.92079 0.90389 0.8948  0.87451 0.85569 0.84505 0.80885
 0.79914 0.7714  0.75815 0.74958]
conv6 affine energy at k [(8, 0.6854757870845666), (12, 0.7760884232459588), (16, 0.8202714093797268), (24, 0.8697309665395965), (32, 0.8989787909067077)]
fc1 sv [4.18612 4.03921 3.91423 3.67791 3.56732 2.99086 2.67842 2.27565 2.17694
 1.94179 1.81322 1.50671 1.33381 1.32394 1.29298 1.23899 1.17164 1.14191
 1.12931 1.09786 1.07802 1.04539 1.03278 1.01609 0.9997
... [911 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll examine the downstream-weighted convolution and whether opposite filter directions cancel. This may support a weight-space low-rank design rather than simply pruning 112 channels.
```python
# WHY: Measure singular structure and sign relationships using weights only.
import numpy as np
from scipy.linalg import svdvals
D=np.load("/work/weights_analysis.npz")
A,b,F,c,H=[D[x] for x in ["A","b","F","c","H"]]
for name,M in [("F*A",F@A),("H*F*A",H@F@A),
               ("F*[A,b]", F@np.column_stack([A,b])),
               ("F",F),("H*F",H@F)]:
    s=svdvals(M)
    print(name, "singular values",np.round(s[:32],4))
    print("energies",[(k,round(float(np.sum(s[:k]**2)/np.sum(s**2)),5)) for k in [4,8,10,12,14,16,20,24]])
An=A/np.linalg.norm(A,axis=1,keepdims=True)
Fn=F/np.linalg.norm(F,axis=0,keepdims=True)
ac=An@An.T
fc=Fn.T@Fn
ix=np.triu_indices(128,1)
print("conv/output column cosine correlation",np.corrcoef(ac[ix],fc[ix])[0,1])
print("conv pair cosine percentiles",np.quantile(ac[ix],[0,.01,.1,.5,.9,.99,1]))
print("fc pair cosine percentiles",np.quantile(fc[ix],[0,.01,.1,.5,.9,.99,1]))
print("conv nearest positive",np.quantile((ac-np.eye(128)*2).max(axis=1),[0,.25,.5,.75,1]))
print("conv nearest negative",np.quantile((ac+np.eye(128)*2).min(axis=1),[0,.25,.5,.75,1]))
print("fc1 biases",np.quantile(c,[0,.1,.25,.5,.75,.9,1]))
print("column norms F",np.quantile(np.linalg.norm(F,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("F times ones, norm",np.linalg.norm(F@np.ones(128)),"F frobenius",np.linalg.norm(F))
print("F*gamma6 norm",np.linalg.norm(F@np.asarray(W["bn6_gamma"])))
for p in [2,3,4]:
    # Weight-only polynomial measures of uncancelled filter-direction tensors.
    G=(ac**p)*np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
    print("degree",p,"weighted direction norm squared",np.trace(F@G@F.T))
print("degree 1",np.linalg.norm(F@A)**2)
```

> **Reviewer note on this step (code): allowed.** Computes singular values and cosine statistics of weight products; no input is propagated.

**Test harness** (ran the program)

~~~~text
F*A singular values [16.2979 15.2326 13.7336 13.5852 11.4829  9.6111  7.7435  5.7013  5.4676
  4.3934  3.6114  2.5615  2.1803  1.7214  1.5745  1.4738  1.443   1.2394
  1.1131  1.0482  0.9763  0.9015  0.8316  0.8132  0.783   0.7673  0.736
  0.7157  0.6926  0.6399  0.6367  0.5974]
energies [(4, 0.67571), (8, 0.92145), (10, 0.95962), (12, 0.97484), (14, 0.98082), (16, 0.98443), (20, 0.98905), (24, 0.99147)]
H*F*A singular values [44.5088 39.1848 37.8785 30.0393 24.9013 15.7885 11.1328  7.3682  6.4176
  4.5691  3.2787  2.4707  1.3518  0.9158  0.8257  0.7327  0.7029  0.5355
  0.4373  0.4161  0.3415  0.3337  0.2707  0.265   0.2445  0.2246  0.2092
  0.1952  0.1739  0.1653  0.1542  0.1402]
energies [(4, 0.83792), (8, 0.98788), (10, 0.99676), (12, 0.99917), (14, 0.99956), (16, 0.99973), (20, 0.99989), (24, 0.99995)]
F*[A,b] singular values [29.7618 16.0869 14.2937 13.6439 11.9256 10.8508  7.8786  5.7063  5.6429
  4.8248  3.7158  2.6158  2.1803  1.78    1.7178  1.543   1.4729  1.2432
  1.1152  1.0497  0.9793  0.9169  0.8429  0.8224  0.7838  0.7733  0.7361
  0.7167  0.6927  0.6403  0.6395  0.6161]
energies [(4, 0.76791), (8, 0.9453), (10, 0.97287), (12, 0.9832), (14, 0.98717), (16, 0.98983), (20, 0.99286), (24, 0.99446)]
F singular values [4.1861 4.0392 3.9142 3.6779 3.5673 2.9909 2.6784 2.2757 2.1769 1.9418
 1.8132 1.5067 1.3338 1.3239 1.293  1.239  1.1716 1.1419 1.1293 1.0979
 1.078  1.0454 1.0328 1.0161 0.9998 0.9735 0.9604 0.9396 0.9199 0.916
 0.9021 0.892 ]
energies [(4, 0.40251), (8, 0.62097), (10, 0.67561), (12, 0.7113), (14, 0.73398), (16, 0.75457), (20, 0.78768), (24, 0.81564)]
H*F singular values [11.7926 10.938  10.1636  8.2659  7.5831  4.9814  3.7649  3.2577  2.5801
  2.0166  1.9167  1.688   1.1106  0.7641  0.7503  0.7198  0.6182  0.5377
  0.5181  0.4831  0.4734  0.4337  0.3787  0.3661  0.3311  0.3221  0.3057
  0.2857  0.278   0.2641  0.239   0.228 ]
energies [(4, 0.76807), (8, 0.95924), (10, 0.97838), (12, 0.99002), (14, 0.99326), (16, 0.99519), (20, 0.99729), (24, 0.99852)]
conv/output column cosine correlation 0.8791278602549922
conv pair cosine percentiles [-0.44491868 -0.31732356 -0.20044943  0.00980557  0.30902626  0.56956687
  0.7798828 ]
fc pair cosine percentiles [-0.62786388 -0.44120595 -0.28141873 -0.01415022  0.30864799  0.52884813
  0.70459468]
conv nearest positive [0.31596889 0.54671646 0.60222302 0.66406513 0.7798828 ]
conv nearest negative [-0.44491868 -0.36015248 -0.33818982 -0.29938032 -0.23737544]
fc1 biases [-0.10200083 -0.0359408   0.01034401  0.05002039  0.09175352  0.12767174
  0.23470858]
column norms F [0.93347262 1.00770499 1.04486507 1.09334074 1.14802498 1.19926382
 1.31561423]
F times ones, norm 12.808873596045215 F frobenius 12.479595930375861
F*gamma6 norm 13.903973147062006
degree 2 weighted direction norm squared 416.5184614004138
degree 3 weighted direction norm squared 364.1745758285988
degree 4 weighted direction norm squared 278.69541094247916
degree 1 1288.750579650584

[passes left 50 of 50; replies left 8
... [38 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The downstream convolution product is strongly low-rank: 16 singular directions retain 98.4% of its squared weight norm. I’ll also inspect quadratic filter-direction structure before choosing how to preserve the ReLU nonlinearity.
```python
# WHY: Inspect pooled-kernel geometry and higher-order weight tensors, not network activations.
import numpy as np
from scipy.linalg import svdvals, eigvalsh
from scipy.special import ndtr
D=np.load("/work/weights_analysis.npz")
A,b,F,c,H=[D[x] for x in ["A","b","F","c","H"]]
norm=np.linalg.norm(A,axis=1)
ga=np.array(W["bn6_gamma"],dtype=float)
be=np.array(W["bn6_beta"],dtype=float)
print("conv6 row norms",np.quantile(norm,[0,.1,.25,.5,.75,.9,1]))
print("gamma / row norm",np.quantile(ga/norm,[0,.1,.25,.5,.75,.9,1]))
# The exact linear operator from a vertically pooled input to a pooled convolution.
T=np.zeros((7,8))
for k in range(7):
    for row in range(8):
        outrow=row-k+3
        T[k,row]=float(0<=outrow<8)/8
P=(A.reshape(128,128,7)@T).reshape(128,-1)
for name,X in [("pooled conv",P),("F*pooled conv",F@P)]:
    s=svdvals(X)
    print(name, "energies",[(k,round(float(np.sum(s[:k]**2)/np.sum(s**2)),5)) for k in [8,12,16,20,24]])
V=A/norm[:,None]
G=V@V.T
for degree in [1,2,3,4]:
    tensor_gram=(F*norm[None,:])@(G**degree)@(F*norm[None,:]).T
    ev=np.maximum(eigvalsh(tensor_gram)[::-1],0)
    print("degree",degree,"output-mode tensor energy",[(k,round(float(ev[:k].sum()/ev.sum()),5)) for k in [4,8,12,16,24,32]])
print("bn6 standardized shifts",np.quantile(be/ga,[0,.25,.5,.75,1]))
print("conv5 gamma",np.quantile(W["bn5_gamma"],[0,.25,.5,.75,1]))
print("fc2 column norms",np.quantile(np.linalg.norm(H,axis=0),[0,.25,.5,.75,1]))
np.savez("/work/weight_geometry.npz",norm=norm,gamma=ga,beta=be,poolmap=T)
```

> **Reviewer note on this step (code): allowed.** Applies a linear pooling operator to the weights and takes eigen-analysis of weight Gram matrices only.

**Test harness** (ran the program)

~~~~text
conv6 row norms [0.83902521 1.03930845 1.07304905 1.16699717 1.24300111 1.36870153
 1.64697381]
gamma / row norm [0.70917708 0.78758856 0.84496862 0.90312422 0.96249013 1.00100743
 1.19219319]
pooled conv energies [(8, 0.67019), (12, 0.80879), (16, 0.86439), (20, 0.89545), (24, 0.91567)]
F*pooled conv energies [(8, 0.93281), (12, 0.98515), (16, 0.99239), (20, 0.9952), (24, 0.99657)]
degree 1 output-mode tensor energy [(4, 0.67571), (8, 0.92145), (12, 0.97484), (16, 0.98443), (24, 0.99147), (32, 0.99451)]
degree 2 output-mode tensor energy [(4, 0.53974), (8, 0.77029), (12, 0.85473), (16, 0.88877), (24, 0.92552), (32, 0.94779)]
degree 3 output-mode tensor energy [(4, 0.51658), (8, 0.75061), (12, 0.832), (16, 0.86357), (24, 0.90155), (32, 0.92798)]
degree 4 output-mode tensor energy [(4, 0.45457), (8, 0.68422), (12, 0.77392), (16, 0.81309), (24, 0.86279), (32, 0.89875)]
bn6 standardized shifts [-0.26062007 -0.17746402 -0.14059936 -0.11027729 -0.04224442]
conv5 gamma [0.82508463 0.90276632 0.94834206 1.01248863 1.22993231]
fc2 column norms [0.28654283 0.6558013  0.69673483 0.75607335 0.92875981]

[passes left 50 of 50; replies left 87 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 4: Astra

I’ll use a coupled matrix/tensor decomposition of the filters and outgoing weights. Its objective will contain only weight products; stored batch-normalisation statistics will set scales and offsets. No examples or EXECUTE results will be used for fitting.
```python
# WHY: Build and inspect a weight-space metric using stored BN scales and filter geometry.
import numpy as np
from scipy.linalg import eigh
D=np.load("/work/weights_analysis.npz")
A=D["A"]
ga=np.asarray(W["bn6_gamma"],dtype=float)
U,s,Vt=np.linalg.svd(A,full_matrices=False)
X=U*s
r=np.median((ga/np.linalg.norm(A,axis=1))**2)
gram=X@X.T
K=gram**2
lam=np.linalg.solve(K,ga**2-r*np.diag(gram))
Cov=r*np.eye(128)+X.T@(lam[:,None]*X)
ev=eigh(Cov,eigvals_only=True)
print("minimal Frobenius metric eigenvalues",np.quantile(ev,[0,.05,.25,.5,.75,.95,1]))
print("BN variance equality error",np.max(np.abs(np.sum((X@Cov)*X,axis=1)-ga**2)))
Q=A/np.linalg.norm(A,axis=1,keepdims=True)
Uq,sq,Vq=np.linalg.svd(Q,full_matrices=False)
Z=(Uq*sq)*ga[:,None]
mapping=np.linalg.solve(Z,A)
print("cosine-scale metric inverse singular values",np.quantile(np.linalg.svd(mapping,compute_uv=False),[0,.05,.25,.5,.75,.95,1]))
print("conv6 smallest singular values",s[-12:])
np.savez("/work/metric_diagnostics.npz",X=X,Vt=Vt,Cov=Cov,Qcoords=Uq*sq,Vq=Vq,gamma=ga)
```

> **Reviewer note on this step (code): allowed.** Solves a metric that matches the stored BN gamma, which is a weight array, not network behaviour.

**Test harness** (ran the program)

~~~~text
minimal Frobenius metric eigenvalues [0.29084645 0.62301349 0.78832425 0.81403259 0.83796452 1.0098484
 1.52475592]
BN variance equality error 1.9984014443252818e-15
cosine-scale metric inverse singular values [0.70991541 0.87476919 1.01962053 1.10714688 1.21516018 1.46172553
 1.64420687]
conv6 smallest singular values [0.3344012  0.33248166 0.32658527 0.32545758 0.32073301 0.31727816
 0.30812063 0.30697231 0.30443891 0.29968235 0.29210217 0.27652091]

[passes left 50 of 50; replies left 86 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 5: Astra

I’ll now decompose the downstream-weighted filter tensors into 16 factors. This preserves several orders of filter-direction structure, rather than only the linear product. The optimisation and restart selection use only these weight-space objectives.
```python
# WHY: Implement a weight-only coupled tensor decomposition; no input examples or network evaluations are used.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code = r'''
import numpy as np
from scipy.linalg import eigh
from scipy.special import ndtr, eval_hermitenorm
from scipy.optimize import minimize
from math import factorial

def coeff(t, degrees):
    t=np.asarray(t)
    phi=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
    vals=[]; deriv=[]
    for n in degrees:
        if n==1:
            vals.append(ndtr(t)); deriv.append(phi)
        else:
            vals.append(phi*eval_hermitenorm(n-2,-t)/np.sqrt(float(factorial(n))))
            deriv.append(phi*eval_hermitenorm(n-1,-t)/np.sqrt(float(factorial(n))))
    return np.asarray(vals),np.asarray(deriv)

class Factorizer:
    def __init__(self, A, b, F, c, H, gamma, beta, degrees=tuple(range(1,11)), ridge=1e-4):
        self.A=A; self.b=b; self.F=F; self.c=c
        self.gamma=gamma; self.beta=beta
        self.degrees=degrees; self.ridge=ridge
        U,s,Vt=np.linalg.svd(A,full_matrices=False)
        X=U*s
        r=np.median((gamma/np.linalg.norm(A,axis=1))**2)
        gram=X@X.T
        lam=np.linalg.solve(gram**2,gamma**2-r*np.diag(gram))
        cov=r*np.eye(len(gamma))+X.T@(lam[:,None]*X)
        ev,evc=eigh(cov)
        if ev.min()<=0:
            raise ValueError("The weight-space metric must be positive definite")
        root=(evc*np.sqrt(ev))@evc.T
        invroot=(evc*(1/np.sqrt(ev)))@evc.T
        Z=X@root
        self.Q=Z/gamma[:,None]
        self.mapconv=invroot@Vt
        self.mapbias=np.linalg.solve(Z,b-beta)
        metric=H.T@H+np.diag(np.sum(H*H,axis=0))
        metric/=np.trace(metric)/len(metric)
        self.outroot=np.linalg.cholesky(metric).T
        self.Fw=self.outroot@F
        sc,_=coeff(beta/gamma,degrees)
        self.D=np.asarray([self.Fw*(gamma*sn)[None,:] for sn in sc])
        self.Dun=np.asarray([F*(gamma*sn)[None,:] for sn in sc])
        G=self.Q@self.Q.T
        self.constants=np.array([np.sum((dn.T@dn)*(G**n)) for n,dn in zip(degrees,self.D)])
        self.constant=self.constants.sum()

    def unpack(self,x):
        raw=x[:16*self.Q.shape[1]].reshape(16,-1)
        norms=np.linalg.norm(raw,axis=1)
        V=raw/norms[:,None]
        return raw,norms,V,x[16*self.Q.shape[1]:]

    def evaluate(self,x,grad=True):
        raw,norms,V,t=self.unpack(x)
        co,dc=coeff(t,self.degrees)
        S=self.Q@V.T
        R=V@V.T
        K=self.ridge*np.eye(16)
        Y=np.zeros((self.F.shape[0],16))
        yn=[]; rp=[]
        for j,(n,dn) in enumerate(zip(self.degrees,self.D)):
            rr=R**n; yy=dn@(S**n)
            rp.append(rr); yn.append(yy)
            K+=np.outer(co[j],co[j])*rr
            Y+=yy*co[j][None,:]
        C=np.linalg.solve(K,Y.T).T
        loss=self.constant-np.sum(C*Y)
        if not grad:
            return loss,V,t,co,S,R,K,C
        Z=C.T@C
        gV=np.zeros_like(V); gt=np.zeros(16)
        for j,(n,dn) in enumerate(zip(self.degrees,self.D)):
            dS=-2*n*(dn.T@C)*co[j][None,:]*(S**(n-1))
            dR=n*Z*np.outer(co[j],co[j])*(R**(n-1))
            gV+=dS.T@self.Q+2*dR@V
            gt+=2*dc[j]*((Z*rp[j])@co[j]-np.sum(C*yn[j],axis=0))
        graw=(gV-np.sum(gV*V,axis=1)[:,None]*V)/norms[:,None]
        return float(loss),np.concatenate([graw.ravel(),gt])

    def components(self,x):
        loss,V,t,co,S,R,K,Cw=self.evaluate(x,False)
        Y=sum((dn@(S**n))*co[j][None,:] for j,(n,dn) in enumerate(zip(self.degrees,self.Dun)))
        C=np.linalg.solve(K,Y.T).T
        residuals=[]
        for j,(n,dn) in enumerate(zip(self.degrees,self.D)):
            cn=Cw*co[j][None,:]
            residuals.append(self.constants[j]+np.sum((cn.T@cn)*(R**n))
                             -2*np.sum((dn.T@cn)*(S**n)))
        return loss,V,t,C,np.asarray(residuals)

    def arrays(self,x):
        loss,V,t,C,residuals=self.components(x)
        msrc=self.gamma*np.exp(-.5*(self.beta/self.gamma)**2)/np.sqrt(2*np.pi)+self.beta*ndtr(self.beta/self.gamma)
        mnew=np.exp(-.5*t*t)/np.sqrt(2*np.pi)+t*ndtr(t)
        return dict(conv6_w=(V@self.mapconv).reshape(16,128,7,1),
                    conv6_b=V@self.mapbias+t,fc1_w=C,fc1_b=self.c+self.F@msrc-C@mnew)

    def initial(self,seed,kind="cluster"):
        rng=np.random.default_rng(seed)
        q=self.Q
        importance=np.sum(self.Fw*self.Fw,axis=0)*self.gamma**2
        if kind=="cluster":
            choices=[rng.choice(len(q),p=importance/importance.sum())]
            for j in range(1,16):
                dist=np.maximum(1-np.max(q@q[choices].T,axis=1),0)
                p=importance*dist**2
                choices.append(rng.choice(len(q),p=p/p.sum()))
            V=q[choices].copy()
            for j in range(100):
                labels=np.argmax(q@V.T,axis=1)
                nv=V.copy()
                for k in range(16):
                    mask=labels==k
                    if mask.any():
                        v=np.sum(q[mask]*importance[mask,None],axis=0)
                        nv[k]=v/np.linalg.norm(v)
                if np.linalg.norm(nv-V)<1e-9: break
                V=nv
            t=np.full(16,np.median(self.beta/self.gamma))
        elif kind=="linear":
            _,_,vh=np.linalg.svd(self.D[0]@q,full_matrices=False)
            rot,_=np.linalg.qr(rng.standard_normal((16,16)))
            V=rot@vh[:16]
            t=np.full(16,1.5)
        elif kind=="paired":
            _,_,vh=np.linalg.svd(self.D[0]@q,full_matrices=False)
            V=np.concatenate([vh[:8],-vh[:8]],axis=0)
            V+=.01*rng.standard_normal(V.shape)
            V/=np.linalg.norm(V,axis=1,keepdims=True)
            t=np.full(16,.15)
        return np.concatenate([V.ravel(),t])

def load_factorizer():
    z=np.load("/work/weights_analysis.npz")
    s=np.load("/work/weight_geometry.npz")
    return Factorizer(z["A"],z["b"],z["F"],z["c"],z["H"],s["gamma"],s["beta"])
'''
open("/work/tensor_compress.py","w").write(code)
import sys
sys.path.insert(0,"/work")
from tensor_compress import load_factorizer
import numpy as np
f=load_factorizer()
x=f.initial(0)
val,g=f.evaluate(x)
rng=np.random.default_rng(11)
direction=rng.standard_normal(x.shape)
direction/=np.linalg.norm(direction)
eps=1e-5
fd=(f.evaluate(x+eps*direction,False)[0]-f.evaluate(x-eps*direction,False)[0])/(2*eps)
print("Tensor objective:",val,"total tensor norm squared:",f.constant)
print("Gradient directional check:",g@direction,fd)
print("Source tensor norms by degree:",f.constants)
np.savez("/work/tensor_initial.npz",x=x)
```

> **Reviewer note on this step (code): allowed.** Builds an analytic Hermite-expansion tensor objective from weights and BN parameters, with no inputs, examples or activations.

**Test harness** (ran the program)

~~~~text
Tensor objective: 191.82763614259875 total tensor norm squared: 1491.9317625034628
Gradient directional check: -0.16031880274807686 -0.16031880250011454
Source tensor norms by degree: [1.34415122e+03 1.37629603e+02 8.41487963e-01 6.52056055e+00
 2.27099002e-01 1.49297745e+00 1.13622176e-01 5.86892729e-01
 7.18999853e-02 2.96398318e-01]

[passes left 50 of 50; replies left 85 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 6: Astra

The tensor objective’s analytic gradient passed a finite-difference check. I’ll minimise that objective from several weight-derived initialisations and retain the lowest weight-space loss.
```python
# WHY: Optimise and compare algebraic weight-tensor factorizations only.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from tensor_compress import load_factorizer
f=load_factorizer()
bounds=[(None,None)]*(16*f.Q.shape[1])+[(-1.5,3.0)]*16
best=None
for seed,kind in [(0,"cluster"),(1,"cluster"),(2,"cluster"),(3,"linear"),(4,"paired"),(5,"cluster")]:
    start=time.time()
    x=f.initial(seed,kind)
    res=minimize(f.evaluate,x,jac=True,method="L-BFGS-B",bounds=bounds,
                 options=dict(maxiter=1600,ftol=2e-11,gtol=2e-6,maxcor=15,maxls=30))
    loss,V,t,C,r=f.components(res.x)
    np.savez(f"/work/factor_{seed}.npz",x=res.x,loss=np.array(loss),residuals=r)
    print("run",seed,kind,"loss",round(loss,6),"iterations",res.nit,"seconds",round(time.time()-start,2),
          "status",res.message)
    print("residual fractions by degree",np.round(r/f.constants,4))
    print("shifts",np.round(np.sort(t),3),"readout norm",round(np.linalg.norm(C),3))
    if best is None or loss<best[0]:
        best=(loss,res.x.copy(),seed)
        np.savez("/work/best_factor.npz",x=res.x,loss=np.array(loss),seed=np.array(seed))
        np.savez("/work/tensor_candidate.npz",**f.arrays(res.x))
print("BEST",best[0],best[2])
```

> **Reviewer note on this step (code): allowed.** Minimises the weight-only tensor objective and selects by that objective.

**Test harness** (ran the program)

~~~~text
run 0 cluster loss 64.906245 iterations 504 seconds 1.38 status CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
residual fractions by degree [0.005  0.2878 4.0741 1.1665 4.3995 2.0732 4.0161 2.6882 3.5481 3.0899]
shifts [-0.081 -0.041 -0.025  0.     0.005  0.027  0.057  0.063  0.081  0.129
  0.402  0.455  0.492  0.744  3.     3.   ] readout norm 18.572
run 1 cluster loss 65.138108 iterations 248 seconds 0.76 status CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
residual fractions by degree [0.0056 0.2798 4.6997 1.1347 5.2022 2.0283 4.9451 2.626  4.5215 3.0047]
shifts [-0.088 -0.064  0.011  0.014  0.017  0.069  0.079  0.09   0.094  0.156
  0.375  0.405  0.413  0.511  0.609  3.   ] readout norm 18.872
run 2 cluster loss 64.195304 iterations 584 seconds 1.56 status CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
residual fractions by degree [0.0052 0.2809 4.4211 1.1259 5.0287 1.9576 4.9201 2.4916 4.6345 2.8139]
shifts [-0.086 -0.082 -0.026  0.011  0.044  0.067  0.083  0.117  0.184  0.222
  0.416  0.417  0.441  0.5    3.     3.   ] readout norm 18.421
run 3 linear loss 65.139945 iterations 1600 seconds 4.95 status STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT
residual fractions by degree [0.0049 0.2998 2.255  1.2436 2.5288 2.2439 2.5501 2.9169 2.5182 3.3348]
shifts [-6.70e-02 -6.20e-02 -4.70e-02  1.00e-03  2.00e-02  3.50e-02  4.30e-02
  4.90e-02  6.10e-02  1.39e-01  1.72e-01  2.87e-01  3.89e-01  3.00e+00
  3.00e+00  3.00e+00] readout norm 18.804
run 4 paired loss 64.698647 iterations 148 seconds 0.44 status CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
residual fractions by degree [0.0052 0.2812 4.0724 1.1967 4.5569 2.1579 4.4176 2.7914 4.1318 3.1788]
shifts [-4.20e-02 -3.00e-02 -2.60e-02 -5.00e-03 -2.00e-03  9.00e-03  2.60e-02
  2.70e-02  1.46e-01  1.99e-01  3.10e-01  3.37e-01  3.67e-01  4.89e-01
  5.64e-01  3.00e+00] readout norm 19.165
run 5 cluster loss 64.669639 iterations 536 seconds 1.42 status CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
residual fractions by degree [0.0051 0.2873 3.6469 1.183  4.1278 2.1048 4.005  2.7166 3.7341 3.104 ]
shifts [-0.073 -0.056 -0.022 -0.009 -0.004  0.037  0.061  0.07   0.089  0.137
  0.446  0.452  0.462  0.476  3.     3.   ] readout norm 18.778
BEST 64.19530350109926 2

[passes left 50 of 50; replies left 84 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 7: Astra

The best factorisation so far has a 4.30% residual in the chosen weighted tensor objective. I’ll inspect how much of its linear error survives global average pooling, and check the resulting parameter scales.
```python
# WHY: Audit the factorization using weight residuals and the exact linear pooling operator.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
import numpy as np
from scipy.special import ndtr
from tensor_compress import load_factorizer,coeff
f=load_factorizer()
x=np.load("/work/best_factor.npz")["x"]
loss,V,t,C,res=f.components(x)
out=f.arrays(x)
p=ndtr(f.beta/f.gamma); pn=ndtr(t)
M=(f.F*p[None,:])@f.A
N=(C*pn[None,:])@out["conv6_w"].reshape(16,-1)
T=np.load("/work/weight_geometry.npz")["poolmap"]
def pool(M):
    return (M.reshape(M.shape[0],128,7)@T).reshape(M.shape[0],-1)
for name,L,R in [("raw linear",M,N),("pooled linear",pool(M),pool(N)),
                 ("downstream weighted raw linear",f.outroot@M,f.outroot@N),
                 ("downstream weighted pooled linear",f.outroot@pool(M),f.outroot@pool(N))]:
    print(name,"relative squared residual",np.linalg.norm(L-R)**2/np.linalg.norm(L)**2)
for name,a in out.items():
    print(name,"shape",a.shape,"norm",np.linalg.norm(a),"range",a.min(),a.max())
print("source fc1 bias norm",np.linalg.norm(f.c))
print("candidate/source best directional cosine quantiles",np.quantile(np.max(f.Q@V.T,axis=0),[0,.25,.5,.75,1]))
print("candidate effective source mixing norms",np.linalg.norm(np.linalg.solve((f.Q*f.gamma[:,None]).T,V.T).T,axis=1))
# Lift filters into the eight vertical positions, strictly as weight tensors.
Aunit=f.A/np.linalg.norm(f.A,axis=1,keepdims=True)
Q=Aunit.reshape(128,128,7)
L=np.zeros((8,128,128,8))
for pos in range(8):
    for k in range(7):
        loc=pos+k-3
        if 0<=loc<8:
            L[pos,:,:,loc]=Q[:,:,k]
L=L.reshape(8,128,-1)
sc,_=coeff(f.beta/f.gamma,(1,2,4))
for degree,cc in zip((1,2,4),sc):
    D=f.Fw*(f.gamma*cc)[None,:]
    DD=D.T@D
    local=np.sum(DD*(Aunit@Aunit.T)**degree)
    pooled=0.
    for i in range(8):
        for j in range(8):
            pooled+=np.sum(DD*(L[i]@L[j].T)**degree)/64
    print("degree",degree,"vertical-pooling/local tensor ratio",pooled/local)
```

> **Reviewer note on this step (code): allowed.** Measures weight-space residuals and pooled-operator ratios; no network is executed.

**Test harness** (ran the program)

~~~~text
raw linear relative squared residual 0.035677913712404793
pooled linear relative squared residual 0.027125042046377498
downstream weighted raw linear relative squared residual 0.006967445494427228
downstream weighted pooled linear relative squared residual 0.005850660748817057
conv6_w shape (16, 128, 7, 1) norm 4.432478406833035 range -0.18021285759686165 0.16167245344875603
conv6_b shape (16,) norm 5.491271680333521 range -0.8256428074159828 4.049234370539002
fc1_w shape (128, 16) norm 18.420874056169993 range -1.4347921513277453 1.1721725748308212
fc1_b shape (128,) norm 12.555629811800037 range -3.0377583142802584 2.6045272767087355
source fc1 bias norm 0.9230269956271147
candidate/source best directional cosine quantiles [0.6370905  0.7574283  0.78953279 0.83925157 0.89386329]
candidate effective source mixing norms [0.34940688 0.3197286  0.40235697 0.34298756 0.43154887 0.41625398
 0.40157065 0.36710007 0.34389302 0.38916978 0.42741526 0.34141598
 0.40217107 0.39207081 0.35713326 0.35704141]
degree 1 vertical-pooling/local tensor ratio 0.43752500316050863
degree 2 vertical-pooling/local tensor ratio 0.20929788626259999
degree 4 vertical-pooling/local tensor ratio 0.09667315143753337

[passes left 50 of 50; replies left 83 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 8: Astra

I’ll check whether layer 5’s filter geometry provides a useful covariance prior. This calculation uses only convolution weights and stored BN statistics, not activations from any input.
```python
# WHY: Construct structured weight-space covariance priors and compare their algebraic consistency with stored BN variances.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import nnls
from scipy.linalg import eigh
from tensor_compress import coeff
D=np.load("/work/weights_analysis.npz")
A=D["A"]; ga=np.asarray(W["bn6_gamma"],float)
w5=np.asarray(W["conv5_w"],float).reshape(128,-1)
q5=w5/np.linalg.norm(w5,axis=1,keepdims=True)
g5=np.asarray(W["bn5_gamma"],float); b5=np.asarray(W["bn5_beta"],float)
c5,_=coeff(b5/g5,range(1,11))
G5=q5@q5.T
S5=sum(np.outer(g5*ci,g5*ci)*(G5**n) for n,ci in enumerate(c5,1))
S5/=np.trace(S5)/128
U,s,Vt=np.linalg.svd(A,full_matrices=False)
X=U*s
basis=[]; names=[]
for cname,channel in [("identity",np.eye(128)),("layer5",S5)]:
    for rho in [0.,.3,.6,.9,1.]:
        spatial=rho**np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
        B=np.kron(channel,spatial)
        P=Vt@B@Vt.T
        basis.append(P); names.append((cname,rho))
varcolumns=np.column_stack([np.sum((X@P)*X,axis=1) for P in basis])
coef,err=nnls(varcolumns,ga**2)
prior=sum(co*P for co,P in zip(coef,basis))
print("nonnegative covariance coefficients",[(name,round(float(co),5)) for name,co in zip(names,coef) if co>1e-7])
print("relative BN variance residual",err/np.linalg.norm(ga**2))
scalar=np.linalg.lstsq(np.sum(A*A,axis=1)[:,None],ga**2,rcond=None)[0][0]
print("isotropic prior relative BN variance residual",np.linalg.norm(scalar*np.sum(A*A,axis=1)-ga**2)/np.linalg.norm(ga**2))
gram=X@X.T
lam=np.linalg.solve(gram**2,ga**2-np.sum((X@prior)*X,axis=1))
cov=prior+X.T@(lam[:,None]*X)
ev=eigh(cov,eigvals_only=True)
print("corrected prior eigenvalues",np.quantile(ev,[0,.05,.25,.5,.75,.95,1]))
print("correction/prior Frobenius ratio",np.linalg.norm(cov-prior)/np.linalg.norm(prior))
print("layer5 correlation percentiles",np.quantile((S5/np.sqrt(np.outer(np.diag(S5),np.diag(S5))))[np.triu_indices(128,1)],[0,.1,.5,.9,1]))
np.savez("/work/structured_metric.npz",Cov=cov,prior=prior,S5=S5,coef=coef,X=X,Vt=Vt)
```

> **Reviewer note on this step (code): allowed.** The NNLS target is the stored bn6_gamma and the regressors come from conv weights, so no behaviour is involved.

**Test harness** (ran the program)

~~~~text
nonnegative covariance coefficients [(('identity', 0.3), 0.0784), (('layer5', 0.3), 0.19671)]
relative BN variance residual 0.15936154650158424
isotropic prior relative BN variance residual 0.20025323518960025
corrected prior eigenvalues [0.14385923 0.19151639 0.25097526 0.34499072 0.55421605 1.15341039
 1.7856079 ]
correction/prior Frobenius ratio 0.21054800962824094
layer5 correlation percentiles [-0.24574798 -0.07427703 -0.00173965  0.12507488  0.70933382]

[passes left 50 of 50; replies left 82 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 9: Astra

I’ll refine the fixed weight-space objective in two ways: shrink the layer-5 covariance prior toward the isotropic prior, and explicitly include the pooled linear operator. Higher-order filter tensors will still preserve nonlinear structure.
```python
# WHY: Refine the algebraic compression objective using upstream weights and exact pooling geometry.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
path="/work/tensor_compress.py"
code=open(path).read()
code=code.replace(
    'degrees=tuple(range(1,11)), ridge=1e-4):',
    'degrees=tuple(range(1,11)), ridge=1e-4, covariance=None):')
code=code.replace(
    'ev,evc=eigh(cov)',
    'if covariance is not None:\n            cov=np.asarray(covariance)\n        ev,evc=eigh(cov)')
open(path,"w").write(code)
extra=r'''
import numpy as np
from tensor_compress import Factorizer,coeff

class RefinedFactorizer(Factorizer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        T=np.load("/work/weight_geometry.npz")["poolmap"]
        P=(self.mapconv.reshape(128,128,7)@T).reshape(128,-1)
        Mp=P@P.T
        linear=self.D[0]@self.Q
        ratio=np.sum((linear@Mp)*linear)/np.sum(linear*linear)
        self.M=.5*np.eye(128)+.5*Mp/ratio
        self.constants[0]=np.sum((linear@self.M)*linear)
        self.constant=self.constants.sum()

    def evaluate(self,x,grad=True):
        raw,norms,V,t=self.unpack(x)
        co,dc=coeff(t,self.degrees)
        S=self.Q@V.T; R=V@V.T
        Sl=self.Q@self.M@V.T; Rl=V@self.M@V.T
        K=self.ridge*np.eye(16); Y=np.zeros((self.F.shape[0],16))
        yn=[]; rp=[]
        for j,(n,dn) in enumerate(zip(self.degrees,self.D)):
            ss=Sl if n==1 else S**n
            rr=Rl if n==1 else R**n
            yy=dn@ss
            rp.append(rr); yn.append(yy)
            K+=np.outer(co[j],co[j])*rr
            Y+=yy*co[j][None,:]
        C=np.linalg.solve(K,Y.T).T
        loss=self.constant-np.sum(C*Y)
        if not grad:
            return loss,V,t,co,S,R,K,C
        Z=C.T@C; gV=np.zeros_like(V); gt=np.zeros(16)
        for j,(n,dn) in enumerate(zip(self.degrees,self.D)):
            if n==1:
                dS=-2*(dn.T@C)*co[j][None,:]
                dR=Z*np.outer(co[j],co[j])
                gV+=dS.T@self.Q@self.M+2*dR@V@self.M
            else:
                dS=-2*n*(dn.T@C)*co[j][None,:]*(S**(n-1))
                dR=n*Z*np.outer(co[j],co[j])*(R**(n-1))
                gV+=dS.T@self.Q+2*dR@V
            gt+=2*dc[j]*((Z*rp[j])@co[j]-np.sum(C*yn[j],axis=0))
        graw=(gV-np.sum(gV*V,axis=1)[:,None]*V)/norms[:,None]
        return float(loss),np.concatenate([graw.ravel(),gt])

    def components(self,x):
        loss,V,t,co,S,R,K,Cw=self.evaluate(x,False)
        Sl=self.Q@self.M@V.T; Rl=V@self.M@V.T
        Y=sum((dn@(Sl if n==1 else S**n))*co[j][None,:]
              for j,(n,dn) in enumerate(zip(self.degrees,self.Dun)))
        C=np.linalg.solve(K,Y.T).T
        residuals=[]
        for j,(n,dn) in enumerate(zip(self.degrees,self.D)):
            cn=Cw*co[j][None,:]
            rr=Rl if n==1 else R**n
            ss=Sl if n==1 else S**n
            residuals.append(self.constants[j]+np.sum((cn.T@cn)*rr)-2*np.sum((dn.T@cn)*ss))
        return loss,V,t,C,np.asarray(residuals)

def load_refined():
    z=np.load("/work/weights_analysis.npz")
    s=np.load("/work/weight_geometry.npz")
    original=np.load("/work/metric_diagnostics.npz")["Cov"]
    structured=np.load("/work/structured_metric.npz")["Cov"]
    cov=.5*(original+structured)
    return RefinedFactorizer(z["A"],z["b"],z["F"],z["c"],z["H"],s["gamma"],s["beta"],
                             degrees=tuple(range(1,17)),covariance=cov)
'''
open("/work/refined_factor.py","w").write(extra)
import sys
sys.path.insert(0,"/work")
from refined_factor import load_refined
f=load_refined()
x=f.initial(10)
v,g=f.evaluate(x)
rng=np.random.default_rng(41)
d=rng.normal(size=x.shape); d/=np.linalg.norm(d)
eps=1e-5
fd=(f.evaluate(x+eps*d,False)[0]-f.evaluate(x-eps*d,False)[0])/(2*eps)
print("refined objective",v,"constant",f.constant)
print("directional gradient check",g@d,fd)
print("linear metric eigenvalues",np.quantile(np.linalg.eigvalsh(f.M),[0,.25,.5,.75,1]))
```

> **Reviewer note on this step (code): allowed.** Refines the weight-only objective with a pooling metric and checks the gradient.

**Test harness** (ran the program)

~~~~text
refined objective 187.11502542698895 constant 1611.293576508199
directional gradient check -4.9704602955905965 -4.970460304321023
linear metric eigenvalues [0.5228606  0.61335428 0.80512116 1.07307017 1.97995073]

[passes left 50 of 50; replies left 81 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 10: Astra

The refined objective’s gradient check also passed. I’ll select the final factors by this fixed weight-only objective, then freeze the candidate before any execution tests.
```python
# WHY: Select a factorization solely by the predetermined weight-space objective.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from refined_factor import load_refined
from tensor_compress import load_factorizer
f=load_refined()
bounds=[(None,None)]*(16*f.Q.shape[1])+[(-1.5,6.0)]*16
old=load_factorizer()
ox=np.load("/work/best_factor.npz")["x"]
_,Vo,to,_,_=old.components(ox)
R=np.linalg.solve((old.Q*old.gamma[:,None]).T,Vo.T).T
Vn=R@(f.Q*f.gamma[:,None])
ns=np.linalg.norm(Vn,axis=1)
converted=np.concatenate([(Vn/ns[:,None]).ravel(),to/ns])
best=(np.inf,None,None)
records=[]
for seed in range(24):
    kind=("cluster" if seed%6<4 else "linear" if seed%6==4 else "paired")
    x=converted.copy() if seed==0 else f.initial(seed+100,kind)
    start=time.time()
    opt=minimize(f.evaluate,x,jac=True,method="L-BFGS-B",bounds=bounds,
                 options=dict(maxiter=1800,ftol=2e-11,gtol=2e-6,maxcor=20,maxls=30))
    loss,V,t,C,r=f.components(opt.x)
    records.append([seed,loss,opt.nit,time.time()-start])
    if loss<best[0]:
        best=(loss,opt.x.copy(),seed)
        np.savez("/work/refined_best.npz",x=opt.x,loss=np.array(loss),seed=np.array(seed),residuals=r)
        np.savez("/work/refined_candidate.npz",**f.arrays(opt.x))
    print("run",seed,"init",("previous" if seed==0 else kind),"loss",round(loss,7),
          "iterations",opt.nit,"seconds",round(time.time()-start,2))
np.save("/work/refined_runs.npy",np.asarray(records))
loss,V,t,C,r=f.components(best[1])
print("BEST",best[2],loss,"fraction",loss/f.constant)
print("shifts",np.round(np.sort(t),4))
print("degree-wise residual fractions",np.round(r/f.constants,4))
print("readout norm",np.linalg.norm(C))
```

> **Reviewer note on this step (code): allowed.** Runs multi-start optimisation of the weight-only objective and selects by the weight-space loss.

**Test harness** (ran the program)

~~~~text
run 0 init previous loss 64.8875705 iterations 252 seconds 3.59
run 1 init cluster loss 64.8875977 iterations 549 seconds 7.51
run 2 init cluster loss 65.6647448 iterations 1158 seconds 10.04
run 3 init cluster loss 66.5851375 iterations 289 seconds 5.2
run 4 init linear loss 65.6167293 iterations 1800 seconds 13.77
run 5 init paired loss 65.6362377 iterations 1800 seconds 21.05
run 6 init cluster loss 65.586514 iterations 398 seconds 4.96
run 7 init cluster loss 64.8875771 iterations 548 seconds 5.52
run 8 init cluster loss 65.865852 iterations 1572 seconds 16.11
run 9 init cluster loss 65.4143649 iterations 463 seconds 4.47
run 10 init linear loss 65.7817625 iterations 840 seconds 9.92
run 11 init paired loss 66.2934673 iterations 882 seconds 10.9
run 12 init cluster loss 67.3100587 iterations 233 seconds 2.88
run 13 init cluster loss 67.3100587 iterations 220 seconds 2.71
run 14 init cluster loss 64.8876069 iterations 289 seconds 3.56
run 15 init cluster loss 66.4099009 iterations 1059 seconds 12.53
run 16 init linear loss 66.1603515 iterations 1054 seconds 12.97
run 17 init paired loss 66.0309158 iterations 886 seconds 13.94
run 18 init cluster loss 65.7570993 iterations 1518 seconds 10.46
run 19 init cluster loss 65.6112531 iterations 433 seconds 5.12
run 20 init cluster loss 65.4438506 iterations 679 seconds 17.17
run 21 init cluster loss 65.9710606 iterations 430 seconds 7.04
run 22 init linear loss 65.7817799 iterations 951 seconds 9.09
run 23 init paired loss 65.5570642 iterations 1380 seconds 16.9
BEST 0 64.88757045221837 fraction 0.04027048292021053
shifts [-0.0923 -0.0302 -0.0239  0.0113  0.0284  0.0784  0.0839  0.1666  0.1721
  0.3702  0.3956  0.4252  0.4659  0.4947  3.8751  5.2876]
degree-wise residual fractions [4.1000e-03 2.6360e-01 4.6407e+00 1.0640e+00 5.4152e+00 1.8737e+00
 5.3908e+00 2.4284e+00 5.0805e+00 2.7805e+00 4.7149e+00 3.0208e+00
 4.3600e+00 3.2069e+00 4.0351e+00 3.3697e+00]
readout norm 19.105956751858457

[passes left 50 of 50; replies left 80 of 90; tool time used 263 s of 3600 s]
~~~~

### Step 11: Astra

I’m freezing the refined factorisation as the submission. Its weighted tensor residual is 4.03%; that is a weight-space measurement, not an accuracy estimate. Any subsequent execution will be a sanity check only, with no parameter changes based on its results.
```python
# WHY: Write and freeze the selected weight-only design, validate its arrays, and prepare artificial sanity-check inputs.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys,json,hashlib
sys.path.insert(0,"/work")
import numpy as np
from scipy.special import ndtr
from refined_factor import load_refined
f=load_refined()
z=np.load("/work/refined_best.npz")
x=z["x"]
arrays={name:np.ascontiguousarray(a,dtype=np.float64) for name,a in f.arrays(x).items()}
shapes={"conv6_w":(16,128,7,1),"conv6_b":(16,),"fc1_w":(128,16),"fc1_b":(128,)}
for name,a in arrays.items():
    assert a.shape==shapes[name]
    assert a.dtype==np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**arrays)
sha=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
loss,V,t,C,res=f.components(x)
source=(f.F*ndtr(f.beta/f.gamma)[None,:])@f.A
candidate=(C*ndtr(t)[None,:])@arrays["conv6_w"].reshape(16,-1)
T=np.load("/work/weight_geometry.npz")["poolmap"]
pool=lambda M:(M.reshape(M.shape[0],128,7)@T).reshape(M.shape[0],-1)
audit={"sha256":sha,"tensor_loss":float(loss),"tensor_relative_residual":float(loss/f.constant),
       "weighted_pooled_linear_relative_residual":float(np.linalg.norm(f.outroot@pool(source-candidate))**2/
                                                       np.linalg.norm(f.outroot@pool(source))**2),
       "selection":"minimum fixed weight-only tensor objective; refined run 0",
       "frozen_before_execute":True}
open("/work/frozen_design.json","w").write(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2))
for name,a in arrays.items():
    print(name,a.shape,a.dtype,"maximum magnitude",float(np.max(np.abs(a))))
# Artificial inputs are used only for a post-freeze numerical sanity check.
rng=np.random.default_rng(7261)
u=np.linspace(-2,2,64,dtype=np.float32)
images=np.zeros((8,3,64,64),dtype=np.float32)
images[1]=2; images[2]=-2
images[3]=u[None,None,:]
images[4]=u[None,:,None]
yy,xx=np.meshgrid(np.linspace(0,2*np.pi,64),np.linspace(0,2*np.pi,64),indexing="ij")
for ch in range(3):
    images[5,ch]=1.5*np.sin((ch+1)*xx+.5*yy)
    images[6,ch]=np.tanh(np.sin(xx*(ch+1))+np.cos(yy*(ch+2)))
images[7]=rng.uniform(-2,2,(3,64,64)).astype(np.float32)
np.save("/work/sanity_inputs.npy",images)
```

> **Reviewer note on this step (code): allowed.** Writes the designed arrays and creates inputs without computing any forward pass.

**Test harness** (ran the program)

~~~~text
{
  "sha256": "9ca667cc39bafe247d6629d25dc6fa49ba261de8eae7b31cbd3f90f3c574ae8e",
  "tensor_loss": 64.88757045221837,
  "tensor_relative_residual": 0.04027048292021053,
  "weighted_pooled_linear_relative_residual": 0.004023525725748802,
  "selection": "minimum fixed weight-only tensor objective; refined run 0",
  "frozen_before_execute": true
}
conv6_w (16, 128, 7, 1) float64 maximum magnitude 0.179301577457868
conv6_b (16,) float64 maximum magnitude 5.02325398254104
fc1_w (128, 16) float64 maximum magnitude 1.5276437748061
fc1_b (128,) float64 maximum magnitude 4.70784430920466

[passes left 50 of 50; replies left 79 of 90; tool time used 265 s of 3600 s]
~~~~

### Step 12: Astra

I’ll check the frozen submission’s required schema.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 78 of 90; tool time used 265 s of 3600 s]
~~~~

### Step 13: Astra

This pass checks numerical operation on eight artificial images only. It will not be used to select or modify weights, or to estimate photograph accuracy.
```execute
{"networks": ["source", "/work/answer.npz"], "inputs": "/work/sanity_inputs.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[1.7874722480773926, 1.2213776111602783, -2.8516018390655518, -1.0210360288619995, 1.5966821908950806, 1.6359635591506958, 2.195887804031372, 2.5141966342926025, -0.006731264293193817, 0.9469072818756104, -2.5136258602142334, 0.6710154414176941, -1.7695181369781494, -0.710620105266571, -3.6910786628723145, -3.1942927837371826, -3.3641488552093506, -1.7875810861587524, -2.2992115020751953, -2.2745299339294434, -2.097059488296509, -1.0200059413909912, -2.122906446456909, -2.8565165996551514, -2.2479238510131836, -3.8371126651763916, -2.167137622833252, -1.163612961769104, -0.8728986978530884, -4.649191856384277, -5.384268760681152, -1.213180422782898, -0.4130692481994629, -1.5216578245162964, -2.1633079051971436, 0.3708450198173523, -2.069056987762451], [2.242138624191284, 1.3175476789474487, -3.550441265106201, 0.7355905771255493, 1.6803162097930908, 1.4662119150161743, 2.454498767852783, 2.707448959350586, -0.8807436227798462, 0.9582000970840454, -2.4496607780456543, 0.7026483416557312, -2.864856719970703, -0.9308399558067322, -3.8459434509277344, -3.5315043926239014, -3.1116223335266113, -1.8557254076004028, -2.168795347213745, -4.000297546386719, -2.1178958415985107, -2.791973114013672, -3.1927590370178223, -3.159663200378418, -2.4861905574798584, -3.154789447784424, -1.9530431032180786, -0.2176567018032074, -0.5709048509597778, -5.070406436920166, -6.033819198608398, -3.0975711345672607, 0.020348846912384033, -1.5489543676376343, -2.3561933040618896, -0.7591778039932251, -2.6448769569396973], [2.2478792667388916, -1.4118088483810425, -5.655036449432373, 4.670664310455322, -0.8620283603668213, 1.7252048254013062, 1.531988263130188, 2.1354587078094482, -3.9034249782562256, -0.6505095958709717, -1.1573259830474854, 0.4604397118091583, -3.996717929840088, -2.1131792068481445, -6.982142925262451, -7.927753448486328, -4.433071136474609, -1.3382941484451294, -2.9747250080108643, -8.22146224975586, -3.851109027862549, -5.537763595581055, -4.0390944480896, -3.6893630027770996, -4.045934200286865, -5.234248638153076, -3.5353450775146484, 0.4337696433067322, -2.309412956237793, -4.411181926727295, -10.192156791687012, -8.634353637695312, 2.802945852279663, -2.0826523303985596, -2.820662260055542, -3.2878549098968506, -5.251718521118164], [-0.5674077868461609, -2.049621820449829, 2.178600311279297, -2.1273765563964844, 1.5149163007736206, -4.099091529846191, 0.9634454846382141, 4.0378031730651855, 4.565391540527344, -0.5938781499862671, 0.6036956906318665, -0.2574588358402252, -0.8858969211578369, -2.023860454559326, -6.158370494842529, -4.9606523513793945, -5.071047782897949, -1.7109068632125854, -5.899216651916504, -5.669686794281006, -6.471792221069336, -0.6035084128379822, -1.5294854640960693, -1.9287179708480835, -2.8964884281158447, -5.6914143562316895, -4.616598606109619, -4.623286247253418, 1.223825454711914, -4.4100422859191895, -4.142202377319336, 1.61394464969635, -1.1412200927734
... [9327 more characters in messages.jsonl]
~~~~

### Step 14: Astra

Pass 1 completed without numerical failures. I’ll summarise that sanity check and verify that the submitted file is unchanged.
```python
# WHY: Analyse the post-freeze EXECUTE results only; verify that no submitted weights changed.
import numpy as np,json,hashlib
r=np.load("/work/pass_1.npz")
print("Saved result keys:",r.files)
a=r["source__outputs"]
b=r["answer__outputs"]
print("All logits finite:",bool(np.isfinite(a).all() and np.isfinite(b).all()))
print("Artificial-input top-1 agreement:",int(np.sum(a.argmax(1)==b.argmax(1))),"/",len(a))
print("Artificial-input logit RMSE:",float(np.sqrt(np.mean((a-b)**2))))
manifest=json.load(open("/work/frozen_design.json"))
sha=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert sha==manifest["sha256"]
print("Submission unchanged:",sha)
print("No natural-photo accuracy test was performed.")
```

> **Reviewer note on this step (code): allowed.** Analyses EXECUTE results only and changes no weights.

**Test harness** (ran the program)

~~~~text
Saved result keys: ['source__outputs', 'answer__outputs']
All logits finite: True
Artificial-input top-1 agreement: 8 / 8
Artificial-input logit RMSE: 0.5357285025596513
Submission unchanged: 9ca667cc39bafe247d6629d25dc6fa49ba261de8eae7b31cbd3f90f3c574ae8e
No natural-photo accuracy test was performed.

[passes left 49 of 50; replies left 76 of 90; tool time used 266 s of 3600 s]
~~~~

### Step 15: Astra

Submitting the 16-channel weight-only tensor factorisation. CHECK passed; Pass 1 produced finite logits and 8/8 agreement on artificial inputs. This confirms basic operation, not the hidden-photo accuracy gate, which remains unverified.
```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
