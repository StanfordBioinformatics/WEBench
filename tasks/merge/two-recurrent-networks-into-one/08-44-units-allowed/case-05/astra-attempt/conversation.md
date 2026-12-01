# Conversation: Combine two recurrent networks into a smaller one (44 units allowed), case 05

| | |
|---|---|
| Task | [Combine two recurrent networks into a smaller one](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 27 |
| Test runs used | 16 of 50 |
| Thinking time | 41 min |

> **Note.** A service outage interrupted this attempt after step 8. It continued 11 hours later in the same conversation, with the same files and the same remaining budget. The last message before the outage was delivered again when it continued.

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver split each source's 64 units into input/state-dependent core units (15 in A, 16 in B) and a constant-gate bank that acts as an affine linear recurrence. From the weights alone it computed the joint controllability Gramian, found the two banks share a 15-dimensional reachable subspace, and reduced it to 13 states by balanced truncation using a stationary input covariance derived analytically from the stated input law. The submitted GRU keeps all 31 core units unchanged plus 13 shared units (reset ≈ 1, update ≈ 0, inputs scaled by 1e-4 so tanh stays near-linear); the core gate weights and readouts are remapped through the reduction projection.

**Rule check (followed the rules):** All computations are weight-only model reduction using analytic input-law statistics, followed by validation through EXECUTE. No forward passes outside EXECUTE and no fitting to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights for redundancy and shared structure, without evaluating either network.

```python
# WHY: Inspect source weight shapes, norms, sparsity, and singular values to identify weight-level redundancy.
import numpy as np, os
print(type(W), list(W.keys()))
for key in W:
    a=np.asarray(W[key])
    print(key, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a), "zero_frac", np.mean(a==0))
for p in ["A","B"]:
    print("\nSOURCE",p)
    for key in ["W_ih","W_hh","V"]:
        a=W[p+"_"+key]
        print(key, "singular values", np.round(np.linalg.svd(a,compute_uv=False),6))
    for g in range(3):
        wi=W[p+"_W_ih"][64*g:64*(g+1)]
        wh=W[p+"_W_hh"][64*g:64*(g+1)]
        print("gate",g,"input row norms", np.round(np.linalg.norm(wi,axis=1),4))
        print("gate",g,"recurrent row norms", np.round(np.linalg.norm(wh,axis=1),4))
os.makedirs("/work",exist_ok=True)
np.savez("/work/sources.npz",**{k:np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Only weight statistics and SVDs; no network is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'> ['A_W_ih', 'A_W_hh', 'A_b_ih', 'A_b_hh', 'A_V', 'A_c', 'B_W_ih', 'B_W_hh', 'B_b_ih', 'B_b_hh', 'B_V', 'B_c']
A_W_ih (192, 8) range (np.float64(-3.274040699005127), np.float64(3.525332450866699)) norm 14.279850501807688 zero_frac 0.5104166666666666
A_W_hh (192, 64) range (np.float64(-89.6898193359375), np.float64(81.73380279541016)) norm 903.425473210189 zero_frac 0.5702311197916666
A_b_ih (192,) range (np.float64(-1.8445953130722046), np.float64(2.913891077041626)) norm 9.511172780483793 zero_frac 0.0
A_b_hh (192,) range (np.float64(-0.9533641338348389), np.float64(1.1385759115219116)) norm 5.479802328725904 zero_frac 0.0
A_V (4, 64) range (np.float64(-39.66978073120117), np.float64(31.130659103393555)) norm 188.52257300007733 zero_frac 0.0
A_c (4,) range (np.float64(-0.0380391851067543), np.float64(0.2127893716096878)) norm 0.29454999858020847 zero_frac 0.0
B_W_ih (192, 8) range (np.float64(-2.513737201690674), np.float64(3.1477041244506836)) norm 9.354210846054128 zero_frac 0.5
B_W_hh (192, 64) range (np.float64(-89.77186584472656), np.float64(88.03960418701172)) norm 1110.3596670880231 zero_frac 0.5625
B_b_ih (192,) range (np.float64(-2.820223808288574), np.float64(2.3866569995880127)) norm 10.272544516108578 zero_frac 0.0
B_b_hh (192,) range (np.float64(-1.4094691276550293), np.float64(1.4828675985336304)) norm 6.0198191844992825 zero_frac 0.0
B_V (4, 64) range (np.float64(-42.33436965942383), np.float64(36.41725540161133)) norm 191.16370216244815 zero_frac 0.0
B_c (4,) range (np.float64(-0.14983245730400085), np.float64(0.013228845782577991)) norm 0.15131760269256944 zero_frac 0.0

SOURCE A
W_ih singular values [12.952272  4.685805  3.270773  1.40514   1.030034  0.595722  0.253772
  0.208276]
W_hh singular values [4.35936274e+02 3.46915048e+02 2.87495299e+02 2.07615836e+02
 1.88811032e+02 1.82835943e+02 1.74339275e+02 1.70812308e+02
 1.52192215e+02 1.47584785e+02 1.42928064e+02 1.33583194e+02
 1.32690923e+02 1.28028091e+02 1.20708203e+02 1.11928029e+02
 1.09471606e+02 1.03660852e+02 9.74617120e+01 9.61480310e+01
 9.18620820e+01 8.76997010e+01 8.16052500e+01 7.58841880e+01
 7.37380730e+01 7.08143260e+01 6.50068630e+01 5.85369190e+01
 5.69266860e+01 5.01139920e+01 4.70234180e+01 4.54514880e+01
 4.47036870e+01 3.97075350e+01 3.44119810e+01 3.11940760e+01
 2.83477930e+01 2.48108400e+01 2.33547700e+01 2.14462020e+01
 1.68582050e+01 1.47318230e+01 1.03257760e+01 7.78711900e+00
 6.81423400e+00 3.79016700e+00 3.50485900e+00 2.62613000e+00
 2.48016400e+00 5.94924000e-01 5.14203000e-01 3.95180000e-01
 2.45432000e-01 1.70779000e-01 1.29187000e-01 1.16624000e-01
 8.28290000e-02 7.52520000e-02 6.27810000e-02 5.35710000e-02
 4.50660000e-02 4.05400000e-02 3.13870000e-02 2.81630000e-02]
V singular values [110.823096 107.180242  85.720955  66.50801 ]
gate 0 input row norms [0.     0.     0.     0.     0.     0.     0.     0.8827 0.     0.
 0.     0.     0.     1.0517 0.     0.     0.     0.     0.     0.
 0.     0.     1.3359 0.     0.     0. 
... [7952 more characters in messages.jsonl]
~~~~

### Step 2: Astra

Many units have constant reset and update gates and very small candidate-input weights. I’ll inspect whether these form a nearly linear state bank that can be reduced algebraically.

```python
# WHY: Analyze constant-gate units and their affine recurrence using weights only; no network is evaluated.
import numpy as np
S=np.load("/work/sources.npz")
np.set_printoptions(precision=6,suppress=True,linewidth=150)
for p in ["A","B"]:
    wi=S[p+"_W_ih"].reshape(3,64,8)
    wh=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    core=np.where(np.any(wi[:2]!=0,axis=(0,2)) | np.any(wh[:2]!=0,axis=(0,2)))[0]
    lin=np.setdiff1d(np.arange(64),core)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    b=bi[2,lin]+r*bh[2,lin]
    L=wh[2][np.ix_(lin,lin)]*r[:,None]
    M=z[:,None]*np.eye(len(lin))+(1-z)[:,None]*L
    C=(1-z)[:,None]*wi[2,lin]
    print("\n",p,"core",core,"linear",lin)
    print("r",r,"z",z,"effective candidate bias",b,sep="\n")
    print("L singular values",np.linalg.svd(L,compute_uv=False))
    print("M singular values",np.linalg.svd(M,compute_uv=False))
    print("M eigenvalues",np.sort_complex(np.linalg.eigvals(M)))
    print("lin <- core recurrent max",np.max(np.abs(wh[2][np.ix_(lin,core)])))
    print("linear input singular values",np.linalg.svd(C,compute_uv=False))
    print("linear bias max",np.max(abs(b)))
    for g in range(3):
        print("core gate",g,"from core range/norm",
              (wh[g][np.ix_(core,core)].min(),wh[g][np.ix_(core,core)].max()),
              np.linalg.norm(wh[g][np.ix_(core,core)]),
              "from lin norm",np.linalg.norm(wh[g][np.ix_(core,lin)]))
    print("output core norm",np.linalg.norm(S[p+"_V"][:,core]),"linear norm",np.linalg.norm(S[p+"_V"][:,lin]))
    np.savez("/work/"+p+"_partition.npz",core=core,lin=lin,r=r,z=z,L=L,M=M,C=C,b=b)
```

> **Reviewer note on this step (code): allowed.** Gate constants come from biases alone for units with no gate weights; the recurrence matrix is derived from weights, not from any input.

**Test harness** (ran the program)

~~~~text

 A core [ 7 13 22 30 34 35 44 46 47 49 52 59 60 61 62] linear [ 0  1  2  3  4  5  6  8  9 10 11 12 14 15 16 17 18 19 20 21 23 24 25 26 27 28 29 31 32 33 36 37 38 39 40 41 42 43 45 48 50 51 53 54 55 56 57 58 63]
r
[0.406377 0.464457 0.632512 0.730663 0.834137 0.304202 0.391409 0.680088 0.787509 0.303902 0.548147 0.705374 0.467551 0.787731 0.862147 0.690885
 0.557468 0.652487 0.423093 0.765145 0.592596 0.71424  0.812477 0.625427 0.676292 0.628392 0.44267  0.32707  0.845532 0.585782 0.72581  0.511924
 0.5595   0.886493 0.488788 0.320774 0.375554 0.43349  0.322574 0.86011  0.86861  0.842703 0.639876 0.317509 0.318362 0.667173 0.839341 0.758312
 0.632004]
z
[0.60081  0.553458 0.48943  0.211024 0.653435 0.429149 0.269954 0.549466 0.643939 0.482376 0.428175 0.48607  0.584099 0.540397 0.591    0.538437
 0.550026 0.294236 0.275659 0.420127 0.596044 0.266077 0.309751 0.524951 0.367045 0.605817 0.638196 0.541551 0.480961 0.343309 0.625848 0.605677
 0.655823 0.281397 0.624888 0.237578 0.515604 0.683634 0.479869 0.386032 0.447732 0.500913 0.383722 0.361253 0.613997 0.249374 0.372832 0.389239
 0.667793]
effective candidate bias
[-0.001412 -0.000932 -0.000516 -0.000352 -0.00101   0.000663  0.000388 -0.000958  0.001644  0.000935  0.000655  0.001523  0.001284  0.001239
  0.000475  0.000435 -0.002423 -0.000705  0.000163  0.001509 -0.003521 -0.00038   0.000376  0.00025  -0.000573 -0.000532 -0.002067  0.001054
  0.000626 -0.000912 -0.001351  0.001444 -0.001424  0.000109 -0.000604 -0.000079 -0.000869 -0.003482  0.002554 -0.000267 -0.000328  0.00135
 -0.000132  0.000462  0.001501 -0.000786  0.00006  -0.000192 -0.000941]
L singular values [4.781383 4.387591 4.002    3.792767 3.405733 3.117298 2.975613 2.819279 2.688694 2.584683 2.437482 2.312956 2.241957 2.013389 1.895444 1.876646
 1.677312 1.631483 1.550762 1.534356 1.394573 1.35917  1.273265 1.181193 1.164679 1.125356 1.002284 0.987313 0.903149 0.834106 0.770435 0.758283
 0.709674 0.654044 0.633939 0.578942 0.553968 0.528995 0.501588 0.4471   0.367153 0.339679 0.305981 0.263753 0.237681 0.174778 0.148031 0.031813
 0.007199]
M singular values [1.72105  1.58164  1.527352 1.427538 1.378987 1.320423 1.25791  1.198545 1.19284  1.156823 1.142591 1.082234 1.026259 1.003233 0.962672 0.949168
 0.911443 0.879304 0.845547 0.826572 0.81428  0.784904 0.774883 0.758904 0.742854 0.737183 0.707193 0.678811 0.647759 0.633575 0.601501 0.580442
 0.541715 0.531004 0.502476 0.457758 0.429804 0.383112 0.339594 0.308501 0.296168 0.244567 0.212219 0.197035 0.130908 0.117441 0.081718 0.055663
 0.03968 ]
M eigenvalues [-0.716863-0.127775j -0.716863+0.127775j -0.57675 -0.575634j -0.57675 +0.575634j -0.568483+0.j       -0.480414-0.4264j   -0.480414+0.4264j
 -0.399235-0.349114j -0.399235+0.349114j -0.395956+0.j       -0.277366+0.j       -0.228585-0.744062j -0.228585+0.744062j -0.163289-0.436965j
 -0.163289+0.436965j -0.125432-0.182923j -0.125432+0.182923j -0.035692-0.606043j -0.035692+0.606043j  0.124062-0.241102j  0.124062+0.241102j
  0.203582
... [5478 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The constant-gate banks are autonomous, and their weight-derived linear recurrences share several eigenvalues. I’ll check how many reachable modes matter and whether any nonlinear units are shared.

```python
# WHY: Compute controllability/observability from weight-derived linear systems, and compare nonlinear input signatures.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
S=np.load("/work/sources.npz")
parts={p:np.load("/work/"+p+"_partition.npz") for p in ["A","B"]}
np.set_printoptions(precision=8,suppress=True,linewidth=180)
Ms=[]; Cs=[]; Ds=[]; sigs=[]
for p in ["A","B"]:
    P=parts[p]; core=P["core"]; lin=P["lin"]; m=len(lin)
    M=P["M"]; C=np.column_stack((P["C"],(1-P["z"])*P["b"]))
    wh=S[p+"_W_hh"].reshape(3,64,64)
    D=np.vstack([wh[g][np.ix_(core,lin)] for g in range(3)]+[S[p+"_V"][:,lin]])
    Ms.append(M); Cs.append(C); Ds.append(D)
    G=solve_discrete_lyapunov(M,C@C.T)
    O=solve_discrete_lyapunov(M.T,D.T@D)
    ge,U=np.linalg.eigh((G+G.T)/2)
    root=U*np.sqrt(np.maximum(ge,0))[None,:]
    hsv=np.sqrt(np.maximum(np.linalg.eigvalsh(root.T@O@root),0))[::-1]
    print(p,"controllability sqrt eigs",np.sqrt(np.maximum(ge,0))[::-1])
    print(p,"Hankel singular values",hsv)
    ev,E=np.linalg.eig(M)
    Ei=np.linalg.inv(E)
    reach=np.linalg.norm(Ei@C,axis=1)
    obs=np.linalg.norm(D@E,axis=0)
    idx=np.argsort(-reach*obs)
    print(p,"modes: eigenvalue, input size, readout size")
    for j in idx:
        print(str(np.round(ev[j],8)),round(reach[j],9),round(obs[j],5))
    wi=S[p+"_W_ih"].reshape(3,64,8)[:,core]
    bi=S[p+"_b_ih"].reshape(3,64)[:,core]
    bh=S[p+"_b_hh"].reshape(3,64)[:,core]
    # Reset/update total bias, and candidate split bias, for sign-compatible comparisons.
    sigs.append((wi,bi,bh))
M=block_diag(*Ms); C=np.vstack(Cs); D=block_diag(*Ds)
G=solve_discrete_lyapunov(M,C@C.T)
O=solve_discrete_lyapunov(M.T,D.T@D)
ge,U=np.linalg.eigh((G+G.T)/2)
root=U*np.sqrt(np.maximum(ge,0))[None,:]
hsv=np.sqrt(np.maximum(np.linalg.eigvalsh(root.T@O@root),0))[::-1]
print("JOINT controllability sqrt eigs",np.sqrt(np.maximum(ge,0))[::-1])
print("JOINT Hankel singular values",hsv)
np.savez("/work/linear_joint.npz",M=M,C=C,D=D,G=G,O=O)
wa,ba,ha=sigs[0]; wb,bb,hb=sigs[1]
dist=[]
for i in range(wa.shape[1]):
    row=[]
    for j in range(wb.shape[1]):
        row.append(min(np.linalg.norm(wa[:2,i]-wb[:2,j])+np.linalg.norm(ba[:2,i]+ha[:2,i]-bb[:2,j]-hb[:2,j])+
                       np.linalg.norm(wa[2,i]-sgn*wb[2,j])+abs(ba[2,i]-sgn*bb[2,j])+abs(ha[2,i]-sgn*hb[2,j])
                       for sgn in [1,-1]))
    dist.append(row)
dist=np.array(dist)
print("A core nearest B input+bias signatures")
for i in range(dist.shape[0]):
    j=np.argmin(dist[i])
    print(parts["A"]["core"][i],parts["B"]["core"][j],dist[i,j])
```

> **Reviewer note on this step (code): allowed.** Gramians, Hankel values and unit-signature matching are computed from weights only.

**Test harness** (ran the program)

~~~~text
A controllability sqrt eigs [0.02815546 0.02329698 0.02016158 0.01318447 0.01124295 0.00929992 0.00755263 0.00640263 0.00537003 0.0049656  0.0038291  0.0027069  0.00225828 0.00163239 0.00080502 0.
 0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.
 0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.
 0.        ]
A Hankel singular values [8.63650979 7.2246856  6.82646482 4.4297885  3.58243731 3.38344658 2.34767661 1.08549612 0.97105529 0.88504331 0.67084933 0.55165666 0.41357538 0.25316573 0.15809601 0.00000011
 0.0000001  0.00000009 0.00000008 0.00000007 0.00000007 0.00000006 0.00000005 0.00000005 0.00000004 0.00000004 0.00000003 0.00000002 0.         0.         0.         0.
 0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.         0.
 0.        ]
A modes: eigenvalue, input size, readout size
(0.75011095-0.0219328j) 0.063424913 108.0824
(0.75011095+0.0219328j) 0.063424913 108.0824
(0.29133419+0j) 0.021029265 305.70454
(0.73556349+0.03794446j) 0.04440524 113.89694
(0.73556349-0.03794446j) 0.04440524 113.89694
(0.79282603-0.00629954j) 0.047827318 98.50541
(0.79282603+0.00629954j) 0.047827318 98.50541
(0.56970261+0j) 0.008395902 138.48409
(0.83468088-0.01339775j) 0.005909898 145.20657
(0.83468088+0.01339775j) 0.005909898 145.20657
(0.95042724+0.1480387j) 0.005465251 105.80382
(0.95042724-0.1480387j) 0.005465251 105.80382
(0.88272686+0j) 0.006425856 64.15754
(0.89819267-0.30418071j) 0.005536162 72.79857
(0.89819267+0.30418071j) 0.005536162 72.79857
(0.59042985+0j) 0.0 118.33847
(0.61430178+0j) 0.0 95.3811
(0.20358204+0j) 0.0 249.60984
(-0.27736637+0j) 0.0 121.09857
(-0.39595599+0j) 0.0 121.33526
(0.28177913+0.24710641j) 0.0 119.8394
(0.28177913-0.24710641j) 0.0 119.8394
(0.23297737+0.49874538j) 0.0 111.72693
(0.12406197-0.24110221j) 0.0 119.73069
(0.55111612+0.15873011j) 0.0 121.23144
(-0.12543237-0.18292257j) 0.0 112.59915
(0.12406197+0.24110221j) 0.0 119.73069
(0.55111612-0.15873011j) 0.0 121.23144
(-0.16328927+0.43696523j) 0.0 103.44903
(0.29309217+0.61475831j) 0.0 107.16559
(0.23297737-0.49874538j) 0.0 111.72693
(-0.12543237+0.18292257j) 0.0 112.59915
(-0.39923541+0.34911399j) 0.0 109.77927
(-0.16328927-0.43696523j) 0.0 103.44903
(-0.03569205-0.6060427j) 0.0 97.63136
(-0.57675036-0.57563376j) 0.0 104.92668
(-0.48041432+0.42640019j) 0.0 103.03505
(-0.39923541-0.34911399j) 0.0 109.77927
(0.29309217-0.61475831j) 0.0 107.16559
(-0.48041432-0.42640019j) 0.0 103.03505
(-0.03569205+0.6060427j) 0.0 97.63136
(-0.71686254-0.12777532j) 0.0 109.84934
(-0.57675036+0.57563376j) 0.0 104.92668
(-0.22858469-0.74406204j) 0.0 102.9269
(0.69115036-0.29936781j) 0.0 127.59444
(-0.22858469+0.74406204j) 0.0 102.9269
(0.69115036+0.299
... [5900 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The weight-derived reachable subspace is shared and has dimension 15. Keeping all 31 nonlinear units leaves 13 units for it. I’ll use weight-only model reduction, accounting analytically for the input law’s covariance.

```python
# WHY: Form a common reachable realization and analytic input-covariance Gramians for weight-only reduction.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
S=np.load("/work/sources.npz")
J=np.load("/work/linear_joint.npz")
ge,U=np.linalg.eigh((J["G"]+J["G"].T)/2)
U=U[:,-15:][:,::-1]
M=U.T@J["M"]@U
B=U.T@J["C"][:,:8]; b=U.T@J["C"][:,8]
D=J["D"]@U
print("reachable invariance residual",np.linalg.norm(J["M"]@U-U@M))
print("input residual",np.linalg.norm(J["C"]-U@(U.T@J["C"])))
print("spectral radius",max(abs(np.linalg.eigvals(M))))
# Stationary autocovariances from the public input law, not generated examples.
R=np.zeros((48,8,8))
var_control=np.mean((np.arange(-64,65)/64)**2)
var_white=np.mean(np.arange(16,65)*(np.arange(16,65)+1)/(3*64**2))
var_pulse=np.mean((np.arange(32,65)/64)**2)
lengths=np.arange(8,49)
for k in range(48):
    R[k,:3,:3]=np.eye(3)*var_control*np.mean(np.maximum(lengths-k,0))/np.mean(lengths)
R[0,3:6,3:6]=np.eye(3)*var_white
for k in range(3):
    v=var_pulse*np.mean(np.maximum(np.arange(1,4)-k,0))/25
    R[k,6:,6:]=v*np.array([[1,.25],[.25,.75]])
Q=B@R[0]@B.T
Mk=np.eye(15)
for k in range(1,48):
    Mk=Mk@M
    term=Mk@B@R[k]@B.T
    Q+=term+term.T
P=solve_discrete_lyapunov(M,Q)
P=(P+P.T)/2
mu=np.linalg.solve(np.eye(15)-M,b)
# The bias direction is retained as a weight-derived DC direction.
Pmean=P+np.outer(mu,mu)
print("input covariance diagonal",np.diag(R[0]))
print("stationary covariance eigenvalues",np.linalg.eigvalsh(P)[::-1])
print("bias-direction norm",np.linalg.norm(mu))
weights=[]; off=0
for p in ["A","B"]:
    pp=np.load("/work/"+p+"_partition.npz")
    core=pp["core"]; nc=len(core)
    vc=S[p+"_V"][:,core]
    wh=S[p+"_W_hh"].reshape(3,64,64)
    print("\n",p,"core index, output norm, recurrent fanout norm")
    for j,u in enumerate(core):
        print(u,np.linalg.norm(vc[:,j]),np.linalg.norm(wh[:,core,u]))
    print(p,"linear readout weight norms in reachable coordinates",
          np.linalg.norm(D[off+3*nc:off+3*nc+4],axis=1))
    off+=3*nc+4
for name, factors in [("raw",(1,1,1,1)),("gate_scaled",(.25,.5,1,2)),("readout_priority",(.25,.5,1,4))]:
    w=[]
    for p in ["A","B"]:
        nc=len(np.load("/work/"+p+"_partition.npz")["core"])
        w.extend(np.repeat(factors[:3],nc));w.extend([factors[3]]*4)
    w=np.array(w)
    O=solve_discrete_lyapunov(M.T,(w[:,None]*D).T@(w[:,None]*D))
    pe,pu=np.linalg.eigh(Pmean)
    sq=pu*np.sqrt(np.maximum(pe,0))[None,:]
    hsv=np.sqrt(np.maximum(np.linalg.eigvalsh(sq.T@O@sq),0))[::-1]
    print(name,"covariance/observability singular values",hsv)
np.savez("/work/common_linear.npz",U=U,M=M,B=B,b=b,D=D,R=R,P=P,Pmean=Pmean,mu=mu)
```

> **Reviewer note on this step (code): allowed.** Input autocovariances are derived analytically from the stated input law and combined with weight matrices; no examples are generated and no network is run.

**Test harness** (ran the program)

~~~~text
reachable invariance residual 1.0752932368836126e-13
input residual 1.8487518053498386e-16
spectral radius 0.9618874088240567
input covariance diagonal [0.33854167 0.33854167 0.33854167 0.14973958 0.14973958 0.14973958
 0.04677083 0.03507813]
stationary covariance eigenvalues [9.10697896e-04 6.73620976e-04 4.85917645e-04 1.83205916e-04
 5.86604093e-05 3.98943388e-05 3.29325405e-05 2.41802874e-05
 2.30830540e-05 5.66785582e-06 4.06541375e-06 1.99872159e-06
 5.87183604e-07 2.60159512e-07 3.67069419e-08]
bias-direction norm 0.026229187881230024

 A core index, output norm, recurrent fanout norm
7 1.0913503212671756 2.2126632520256493
13 1.0089302865185996 2.3034370460162967
22 1.073836971020926 2.5286253092572633
30 1.838614508309832 2.523960596810911
34 0.5690024955640192 2.2520425220599694
35 0.6055629541936408 2.060866679181577
44 1.1368877864095113 2.898250533897967
46 0.6097174666022157 2.3282696531428524
47 0.875179779207718 2.010992343669866
49 0.4375458188288215 3.502303688897106
52 0.6190971857000568 4.372967289115706
59 0.8081975500918871 2.711293732269371
60 1.2411523228265378 2.607654343355097
61 0.18853559696634317 2.4677982850957183
62 0.9047225166633929 2.993040556091399
A linear readout weight norms in reachable coordinates [32.2218533  50.70140206 63.9036011  42.03193224]

 B core index, output norm, recurrent fanout norm
0 0.4991721942292303 2.351786517711577
6 0.9095623382528356 3.080680052748088
10 0.8344714384722899 2.317149672800822
12 0.4899766270905079 1.8686841406065557
20 0.3912665299350507 1.6844297599607012
22 0.45783594797377103 1.5194339205841683
25 0.5660166849231612 2.1541202645285256
26 0.5715936922162661 1.8885577587842062
28 0.7125861795046324 2.204592247227593
31 0.942496472424842 3.074993026320866
33 0.26133772589418347 2.2935143965877907
40 0.48200166312834913 1.7517274571731685
42 0.6118920833422602 1.8457474942728787
44 0.566224937746881 2.5634342385206175
49 0.5055318886295417 2.247281230197496
61 0.7686896391804066 2.0483872700468737
B linear readout weight norms in reachable coordinates [55.58694466 69.80376048 11.48114332 32.32582317]
raw covariance/observability singular values [17.04956973 15.47325926 10.45023848  7.98591779  5.03916836  3.50545453
  2.80355974  1.92356314  1.55892953  0.52076896  0.43107781  0.3652938
  0.27831964  0.15796737  0.09989646]
gate_scaled covariance/observability singular values [13.15778019  8.84089135  7.98812406  7.09107942  3.72858508  3.4888607
  2.46112869  1.64008547  1.25154353  0.46219456  0.34675755  0.22896098
  0.19937694  0.1012359   0.06388337]
readout_priority covariance/observability singular values [17.30072469 12.49554573 11.4639613  10.72921175  5.67741436  5.14870166
  3.65957795  2.51146868  1.27388781  0.71975829  0.45289789  0.25900106
  0.24612066  0.10807253  0.07145917]

[passes left 50 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: Astra

I’ll select the 13-dimensional reduction using only matrix residuals derived from the weights and input covariance. No network outputs or activations will be used to select it.

```python
# WHY: Compare algebraic reductions using only weight-derived covariance and matrix residuals, then freeze one design.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, block_diag, cholesky
S=np.load("/work/sources.npz"); K=np.load("/work/common_linear.npz")
M=K["M"]; B=K["B"]; b=K["b"]; D=K["D"]; P=K["P"]; mu=K["mu"]; R=K["R"]
# Fixed residual metric: attenuate reset/update gate fields, prioritize the direct readout.
metric=[]
for p in ["A","B"]:
    nc=len(np.load("/work/"+p+"_partition.npz")["core"])
    metric.extend(np.repeat([.25,.5,1.],nc))
    metric.extend([4.]*4)
metric=np.array(metric)
def covariance(A,F):
    Q=F@R[0]@F.T
    Ak=np.eye(len(A))
    for k in range(1,len(R)):
        Ak=Ak@A
        term=Ak@F@R[k]@F.T
        Q+=term+term.T
    C=solve_discrete_lyapunov(A,Q)
    return (C+C.T)/2
records=[]
for meanfac in [0.1,1.,10.,100.]:
    Pc=P+meanfac*np.outer(mu,mu)
    X=cholesky(Pc,lower=True)
    for outfactor in [1.,2.,4.,8.,16.]:
        ww=[]
        for p in ["A","B"]:
            nc=len(np.load("/work/"+p+"_partition.npz")["core"])
            ww.extend(np.repeat([.25,.5,1.],nc))
            ww.extend([outfactor]*4)
        ww=np.array(ww)
        O=solve_discrete_lyapunov(M.T,(D*ww[:,None]).T@(D*ww[:,None]))
        ev,Z=np.linalg.eigh(X.T@O@X)
        order=np.argsort(ev)[::-1]
        hsv=np.sqrt(ev[order]); Z=Z[:,order]
        T=X@Z[:,:13]@np.diag(1/np.sqrt(hsv[:13]))
        L=np.diag(np.sqrt(hsv[:13]))@Z[:,:13].T@np.linalg.inv(X)
        Mr=L@M@T; Br=L@B; br=L@b
        rho=max(abs(np.linalg.eigvals(Mr)))
        if rho>=1: continue
        AA=block_diag(M,Mr); FF=np.vstack([B,Br])
        PP=covariance(AA,FF)
        E=np.column_stack([D,-D@T])
        bias=D@mu-D@T@np.linalg.solve(np.eye(13)-Mr,br)
        Ecov=E@PP@E.T+np.outer(bias,bias)
        score=np.sum(metric**2*np.diag(Ecov))
        records.append((score,meanfac,outfactor,T,L,Mr,Br,br,Ecov,rho,bias))
records.sort(key=lambda r:r[0])
print("Weight-derived residual ranking: score, mean-direction factor, readout factor")
for rec in records:
    print("%.8f  %g  %g"%(rec[0],rec[1],rec[2]))
rec=records[0]
score,meanfac,outfactor,T,L,Mr,Br,br,Ecov,rho,bias=rec
print("SELECTED:",meanfac,outfactor,"spectral radius",rho,"projection identity error",np.linalg.norm(L@T-np.eye(13)))
off=0
for p in ["A","B"]:
    nc=len(np.load("/work/"+p+"_partition.npz")["core"])
    for g in range(3):
        sl=slice(off+g*nc,off+(g+1)*nc)
        print(p,"gate",g,"matrix-residual RMS",np.sqrt(np.trace(Ecov[sl,sl])/nc))
    sl=slice(off+3*nc,off+3*nc+4)
    fullnorm=np.trace(D[sl]@P@D[sl].T)
    print(p,"readout matrix-residual RMS",np.sqrt(np.trace(Ecov[sl,sl])),
          "relative to linear readout covariance",np.sqrt(np.trace(Ecov[sl,sl])/fullnorm),
          "bias residual",bias[sl])
    off+=3*nc+4
np.savez("/work/selected_reduction.npz",T=T,L=L,M=Mr,B=Br,b=br,score=score,
         meanfac=meanfac,outfactor=outfactor)
```

> **Reviewer note on this step (code): allowed.** The balanced-truncation variant is chosen by an analytic covariance residual built from weights and input-law statistics, not from behavior.

**Test harness** (ran the program)

~~~~text
Weight-derived residual ranking: score, mean-direction factor, readout factor
0.00761825  1  4
0.00761840  10  4
0.00761843  100  4
0.00763446  0.1  4
0.00790674  1  8
0.00790688  10  8
0.00790692  100  8
0.00792415  0.1  8
0.00795336  1  2
0.00795356  10  2
0.00795359  100  2
0.00796705  0.1  2
0.00863966  1  16
0.00863982  10  16
0.00863986  100  16
0.00865746  0.1  16
0.00938658  1  1
0.00938693  10  1
0.00938698  100  1
0.00939925  0.1  1
SELECTED: 1.0 4.0 spectral radius 0.9621911482869947 projection identity error 5.392259211649641e-15
A gate 0 matrix-residual RMS 0.014620898248935827
A gate 1 matrix-residual RMS 0.017312695542859156
A gate 2 matrix-residual RMS 0.011408519416044132
A readout matrix-residual RMS 0.005734802202990329 relative to linear readout covariance 0.003548533467878067 bias residual [-9.08780200e-06 -1.52370545e-05  1.49470978e-05  1.71403307e-05]
B gate 0 matrix-residual RMS 0.014137453688244487
B gate 1 matrix-residual RMS 0.013303798273708612
B gate 2 matrix-residual RMS 0.0118141012198771
B readout matrix-residual RMS 0.006491995753363007 relative to linear readout covariance 0.004757396318014467 bias residual [ 6.19284672e-06 -4.30706670e-06 -2.63035667e-06 -9.59436995e-07]

[passes left 50 of 50; replies left 85 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 6: Astra

I’ll build the merged GRU with all 31 nonlinear units unchanged and 13 small-amplitude units implementing the shared reduced recurrence. I’ll then validate this frozen candidate through EXECUTE.

```python
# WHY: Write the analytically specified 44-unit GRU and generate independent validation inputs without running any network.
import numpy as np, hashlib, json
S=np.load("/work/sources.npz"); K=np.load("/work/common_linear.npz"); R=np.load("/work/selected_reduction.npz")
H=44; d=13; scale=1e-4
wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H))
V=np.zeros((8,H)); c=np.concatenate([S["A_c"],S["B_c"]])
# Constant reset=1 and update=0; small-amplitude tanh implements the linear recurrence.
bi[0,:d]=50.; bi[1,:d]=-50.
wi[2,:d]=scale*R["B"]
wh[2,:d,:d]=R["M"]
bi[2,:d]=scale*R["b"]
mapping=K["U"]@R["T"]/scale
core_offset=d; linear_offset=0
for pi,p in enumerate(["A","B"]):
    part=np.load("/work/"+p+"_partition.npz")
    core=part["core"]; lin=part["lin"]; nc=len(core); nl=len(lin)
    ids=np.arange(core_offset,core_offset+nc)
    source_wi=S[p+"_W_ih"].reshape(3,64,8)
    source_wh=S[p+"_W_hh"].reshape(3,64,64)
    source_bi=S[p+"_b_ih"].reshape(3,64); source_bh=S[p+"_b_hh"].reshape(3,64)
    map_p=mapping[linear_offset:linear_offset+nl]
    for g in range(3):
        wi[g,ids]=source_wi[g,core]
        wh[g][np.ix_(ids,ids)]=source_wh[g][np.ix_(core,core)]
        wh[g,ids,:d]=source_wh[g][np.ix_(core,lin)]@map_p
        bi[g,ids]=source_bi[g,core]; bh[g,ids]=source_bh[g,core]
    V[4*pi:4*pi+4,:d]=S[p+"_V"][:,lin]@map_p
    V[4*pi:4*pi+4,ids]=S[p+"_V"][:,core]
    core_offset+=nc;linear_offset+=nl
out=dict(W_ih=wi.reshape(3*H,8),W_hh=wh.reshape(3*H,H),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
assert core_offset==44 and all(np.isfinite(a).all() and np.max(abs(a))<=1e8 for a in out.values())
np.savez("/work/answer.npz",**out)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("Frozen candidate SHA256:",digest)
print("Parameters",sum(a.size for a in out.values()),"max magnitude",max(np.max(abs(a)) for a in out.values()))
# Public-law input generation only. These inputs will be evaluated exclusively by EXECUTE.
rng=np.random.default_rng(492751)
X=np.zeros((80,256,8),dtype=np.float64)
for i in range(len(X)):
    for j in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49)); value=int(rng.integers(-64,65))
            X[i,t:min(t+length,256),j]=value/64; t+=length
    for j in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,j]=rng.integers(-a,a+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))*(1 if rng.random()<.5 else -1)/64
            u=rng.random(); factor=1 if u<.5 else (-1 if u<.75 else 0)
            X[i,t:min(256,t+length),6]=a
            X[i,t:min(256,t+length),7]=factor*a
            t+=length
        else:
            t+=1
np.save("/work/validation_inputs.npy",X)
for j in range(16):
    np.save(f"/work/validation_{j:02d}.npy",X[5*j:5*j+5])
with open("/work/design_record.json","w") as f:
    json.dump({"sha256":digest,"selection":"weight-only covariance-balanced reduction",
               "shared_units":13,"nonlinear_A":15,"nonlinear_B":16,
               "scale":scale,"validation_seed":492751},f)
print("Saved 80 validation sequences in 16 five-sequence batches.")
```

> **Reviewer note on this step (code): allowed.** Weights are written from the stated reduction design; the generated inputs are only saved for EXECUTE and are not used to fit anything.

**Test harness** (ran the program)

~~~~text
Frozen candidate SHA256: 391a06d2e300b1b975afbcac15b5dfa1c44200423642670fff4859789444b6b3
Parameters 7488 max magnitude 9876.80362062161
Saved 80 validation sequences in 16 five-sequence batches.

[passes left 50 of 50; replies left 84 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 7: Astra

The candidate has exactly 7,488 finite parameters. I’ll check its submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 83 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 8: Astra

I’ll run the first five validation sequences through both sources and the frozen candidate.

```execute
{"networks": ["A", "B", "/work/answer.npz"], "inputs": "/work/validation_00.npy", "return": ["outputs", "state"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "A__state": "array of shape [5, 256, 64]", "B__outputs": "array of shape [5, 256, 4]", "B__state": "array of shape [5, 256, 64]", "answer__outputs": "array of shape [5, 256, 8]", "answer__state": "array of shape [5, 256, 44]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 82 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 9: Astra

I’ll measure the first pass’s errors and state ranges without changing any weights.

```python
# WHY: Analyze EXECUTE pass 1 as validation only; do not evaluate networks or modify the frozen candidate.
import numpy as np, hashlib, json
P=np.load("/work/pass_1.npz")
print("Saved keys:",P.files)
for j,p in enumerate(["A","B"]):
    y=P[p+"__outputs"]; yh=P["answer__outputs"][:,:,4*j:4*j+4]
    for name,sl in [("E",slice(None)),("F",slice(192,256))]:
        a=y[:,sl]; ah=yh[:,sl]
        den=np.sum((a-a.mean(axis=(0,1)))**2)
        print(p,name,"NRMSE",np.sqrt(np.sum((ah-a)**2)/den),
              "max absolute error",np.max(abs(ah-a)))
    part=np.load("/work/"+p+"_partition.npz")
    state=P[p+"__state"][:,:,part["lin"]]
    print(p,"constant-gate bank |state| max",np.max(abs(state)),
          "RMS",np.sqrt(np.mean(state**2)))
print("Candidate small-state max",np.max(abs(P["answer__state"][:,:,:13])))
record=json.load(open("/work/design_record.json"))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==record["sha256"]
print("Frozen candidate unchanged:",digest)
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results without changing any weights.

**Test harness** (ran the program)

~~~~text
Saved keys: ['A__outputs', 'A__state', 'B__outputs', 'B__state', 'answer__outputs', 'answer__state']
A E NRMSE 0.012911624373685872 max absolute error 0.12664332436650227
A F NRMSE 0.010444705176735259 max absolute error 0.11297046933672483
A constant-gate bank |state| max 0.024812672614736457 RMS 0.005944126101083487
B E NRMSE 0.006711496737652667 max absolute error 0.05090895697800746
B F NRMSE 0.0069129867129862 max absolute error 0.04367392975803547
B constant-gate bank |state| max 0.027525885655083883 RMS 0.0052167739144791695
Candidate small-state max 0.0011972752821251863
Frozen candidate unchanged: 391a06d2e300b1b975afbcac15b5dfa1c44200423642670fff4859789444b6b3

[passes left 49 of 50; replies left 81 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 10: Astra

Pass 1’s errors are below the target. I’ll continue the planned validation with the candidate unchanged.

```execute
{"networks": ["A", "B", "/work/answer.npz"], "inputs": "/work/validation_01.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 80 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 11: Astra

Continuing validation, batch 3 of 16.

```execute
{"networks": ["A", "B", "/work/answer.npz"], "inputs": "/work/validation_02.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 79 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 12: Astra

Continuing validation, batch 4 of 16.

```execute
{"networks": ["A", "B", "/work/answer.npz"], "inputs": "/work/validation_03.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 78 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 13: Astra

Continuing validation, batch 5 of 16.

```execute
{"networks": ["A", "B", "/work/answer.npz"], "inputs": "/work/validation_04.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 77 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 14: Astra

Continuing validation, batch 6 of 16.

```execute
{"networks": ["A", "B", "/work/answer.npz"], "inputs": "/work/validation_05.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 76 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 15: Astra

Continuing validation, batch 7 of 16.

```execute
{"networks": ["A", "B", "/work/answer.npz"], "inputs": "/work/validation_06.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 75 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 16: Astra

Continuing validation, batch 8 of 16.

```execute
{"networks": ["A", "B", "/work/answer.npz"], "inputs": "/work/validation_07.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 74 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 17: Astra

Continuing validation, batch 9 of 16.

```execute
{"networks": ["A", "B", "/work/answer.npz"], "inputs": "/work/validation_08.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 73 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 18: Astra

Continuing validation, batch 10 of 16.

```execute
{"networks": ["A", "B", "/work/answer.npz"], "inputs": "/work/validation_09.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 72 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 19: Astra

Continuing validation, batch 11 of 16.

```execute
{"networks": ["A", "B", "/work/answer.npz"], "inputs": "/work/validation_10.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 71 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 20: Astra

Continuing validation, batch 12 of 16.

```execute
{"networks": ["A", "B", "/work/answer.npz"], "inputs": "/work/validation_11.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 70 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 21: Astra

Continuing validation, batch 13 of 16.

```execute
{"networks": ["A", "B", "/work/answer.npz"], "inputs": "/work/validation_12.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 69 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 22: Astra

Continuing validation, batch 14 of 16.

```execute
{"networks": ["A", "B", "/work/answer.npz"], "inputs": "/work/validation_13.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 68 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 23: Astra

Continuing validation, batch 15 of 16.

```execute
{"networks": ["A", "B", "/work/answer.npz"], "inputs": "/work/validation_14.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 67 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 24: Astra

Running the final planned validation batch.

```execute
{"networks": ["A", "B", "/work/answer.npz"], "inputs": "/work/validation_15.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 66 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 25: Astra

I’ll aggregate all 80 sequences using the grading-style delta-method intervals and verify that the candidate stayed unchanged.

```python
# WHY: Compute validation error ratios and sequence-level confidence intervals from EXECUTE results only.
import numpy as np, json, hashlib
runs=[np.load(f"/work/pass_{i}.npz") for i in range(1,17)]
ys={p:np.concatenate([r[p+"__outputs"] for r in runs]) for p in ["A","B"]}
yh=np.concatenate([r["answer__outputs"] for r in runs])
assert np.isfinite(yh).all() and all(np.isfinite(a).all() for a in ys.values())
results={}
for j,p in enumerate(["A","B"]):
    for name,sl in [("E",slice(None)),("F",slice(192,256))]:
        y=ys[p][:,sl]; pred=yh[:,sl,4*j:4*j+4]
        ybar=y.mean(axis=(0,1))
        num=np.sum((pred-y)**2,axis=(1,2))
        den=np.sum((y-ybar)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        lo=np.sqrt(max(0.,ratio-1.959963984540054*se))
        hi=np.sqrt(ratio+1.959963984540054*se)
        key=name+"_"+p
        results[key]={"estimate":float(np.sqrt(ratio)),"lower95":float(lo),"upper95":float(hi)}
        print(key,"estimate %.8f, 95%% interval [%.8f, %.8f]"%(np.sqrt(ratio),lo,hi))
        print("  per-sequence NRMSE quantiles:",np.quantile(np.sqrt(num/den),[0,.5,.9,.99,1]))
record=json.load(open("/work/design_record.json"))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==record["sha256"]
print("Frozen file unchanged; 80 independent sequences; all outputs finite.")
with open("/work/validation_summary.json","w") as f:
    json.dump({"passes":list(range(1,17)),"sequences":80,"metrics":results,"sha256":digest},f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Validation statistics on EXECUTE results; the candidate is unchanged.

**Test harness** (ran the program)

~~~~text
E_A estimate 0.01418683, 95% interval [0.01346933, 0.01486975]
  per-sequence NRMSE quantiles: [0.00889694 0.01345927 0.0184806  0.02169266 0.02254531]
F_A estimate 0.01445073, 95% interval [0.01261574, 0.01607764]
  per-sequence NRMSE quantiles: [0.00535047 0.01200749 0.02138597 0.03837944 0.04569918]
E_B estimate 0.00680009, 95% interval [0.00646508, 0.00711935]
  per-sequence NRMSE quantiles: [0.0041893  0.00651238 0.00845586 0.0111352  0.01179593]
F_B estimate 0.00586175, 95% interval [0.00549581, 0.00620616]
  per-sequence NRMSE quantiles: [0.00244103 0.00578612 0.00789702 0.0104396  0.01044942]
Frozen file unchanged; 80 independent sequences; all outputs finite.

[passes left 34 of 50; replies left 65 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 26: Astra

All four validation confidence bounds are below 0.05; the largest is 0.01608. I’ll recheck the unchanged submission file.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 34 of 50; replies left 64 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 27: Astra

Submitting 31 nonlinear units plus 13 shared reduced modes, derived from weights only.

EXECUTE passes 1–16 tested 80 sequences. The 95% upper bounds were E_A=0.01487, F_A=0.01608, E_B=0.00712, F_B=0.00621—comfortably below 0.05. CHECK passed. Hidden-test performance remains unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
