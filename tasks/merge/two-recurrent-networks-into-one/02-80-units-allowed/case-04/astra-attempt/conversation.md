# Conversation: Combine two recurrent networks into a smaller one (80 units allowed), case 04

| | |
|---|---|
| Task | [Combine two recurrent networks into a smaller one](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 19 |
| Test runs used | 10 of 50 |
| Thinking time | 13 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver split each source into variable-gate units (15 in A, 16 in B, 31 in total) and constant-gate units (97 in total), whose small-signal dynamics are linear with matrix diag(z)+(1-z)r·W_hn; it built the joint block-diagonal linear system and its reachability Gramian, which has only 15 non-negligible directions. It kept these 15 directions, added 34 more from the top of a cubic-Taylor forcing Gramian (a weight contraction), and turned the 49-dimensional basis into 49 actual source units by pivoted-QR interpolation (DEIM-like). Those 49 units keep their own gate biases, input weights and candidate rows times a lifting map L; the 31 variable-gate units are copied verbatim, with their recurrent and output weights composed with L.

**Rule check (followed the rules):** All weights were built analytically from weight-only linear-system reductions before any EXECUTE pass, and the passes served only for validation. No execution outside EXECUTE and no fitting was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights for redundancy and shared structure, without running either network.

```python
# WHY: Inspect source weight structure and preserve a local weight-only copy for later analysis.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("keys", list(W.keys()))
np.savez("/work/sources.npz", **{k: np.asarray(v) for k,v in W.items()})
for p in ("A","B"):
    print("\nSOURCE",p)
    for name in ("W_ih","W_hh","b_ih","b_hh","V","c"):
        a=np.asarray(W[p+"_"+name])
        print(name,a.shape,"min/max",a.min(),a.max(),"norm",np.linalg.norm(a),"zeros",np.mean(a==0))
        if name in ("W_ih","W_hh","V"):
            s=np.linalg.svd(a,compute_uv=False)
            print("singular values",np.round(s[:20],5), "tail",np.round(s[-10:],7))
    for g in range(3):
        print("gate",g,"input row norm quantiles",np.quantile(np.linalg.norm(W[p+"_W_ih"][64*g:64*(g+1)],axis=1),[0,.25,.5,.75,1]))
        print("gate",g,"rec row norm quantiles",np.quantile(np.linalg.norm(W[p+"_W_hh"][64*g:64*(g+1)],axis=1),[0,.25,.5,.75,1]))
```

> **Reviewer note on this step (code): allowed.** Only weight statistics and SVDs are computed.

**Test harness** (ran the program)

~~~~text
keys ['A_W_ih', 'A_W_hh', 'A_b_ih', 'A_b_hh', 'A_V', 'A_c', 'B_W_ih', 'B_W_hh', 'B_b_ih', 'B_b_hh', 'B_V', 'B_c']

SOURCE A
W_ih (192, 8) min/max -2.426734447479248 2.584853172302246 norm 12.848238205134306 zeros 0.5104166666666666
singular values [11.21124  5.95026  1.33781  0.89984  0.86065  0.63103  0.40162  0.28295] tail [11.2112381  5.9502642  1.3378064  0.8998423  0.8606544  0.6310262
  0.4016188  0.2829509]
W_hh (192, 64) min/max -102.40699768066406 97.71482849121094 norm 1211.2942531247413 zeros 0.5702311197916666
singular values [590.90152 442.90572 408.33493 285.65152 247.78262 239.36391 222.81347
 208.10998 196.66937 193.05013 186.37785 181.45969 169.95449 166.32383
 159.76462 151.12241 149.43948 138.29706 135.89749 129.05788] tail [0.0775192 0.0546673 0.0481587 0.0390197 0.0349035 0.0329168 0.0316541
 0.0267031 0.0222349 0.0167125]
b_ih (192,) min/max -1.941835880279541 2.4232194423675537 norm 10.077572490213875 zeros 0.0
b_hh (192,) min/max -1.339294672012329 1.0059187412261963 norm 5.280186657141727 zeros 0.0
V (4, 64) min/max -53.49414825439453 39.02521514892578 norm 196.07042001382615 zeros 0.0
singular values [117.82824 105.78996  96.18909  64.15807] tail [117.8282448 105.789955   96.1890935  64.1580707]
c (4,) min/max -0.018052181228995323 0.17825333774089813 norm 0.19009880076261942 zeros 0.0
gate 0 input row norm quantiles [0.         0.         0.         0.         2.84006804]
gate 0 rec row norm quantiles [  0.           0.           0.           0.         246.41687601]
gate 1 input row norm quantiles [0.        0.        0.        0.        2.6847719]
gate 1 rec row norm quantiles [  0.           0.           0.           0.         301.19139528]
gate 2 input row norm quantiles [1.84338162e-03 3.62531804e-03 5.37128804e-03 1.20570129e-02
 2.50251486e+00]
gate 2 rec row norm quantiles [  1.01271801   1.47097979   2.90570709   6.63720322 168.10665108]

SOURCE B
W_ih (192, 8) min/max -1.4275606870651245 1.3802522420883179 norm 6.454786036427939 zeros 0.5
singular values [5.85732 2.01291 0.9786  0.8784  0.872   0.7096  0.4229  0.36369] tail [5.8573174 2.0129121 0.9786044 0.8784    0.8719978 0.7095993 0.4228995
 0.3636917]
W_hh (192, 64) min/max -172.4132537841797 140.4609832763672 norm 1642.9993485762575 zeros 0.5625
singular values [751.74638 637.47952 504.35423 370.28395 342.59527 317.22419 307.24267
 300.71064 269.86821 260.46451 255.30175 250.61684 245.0177  234.98424
 232.06487 217.83231 208.63091 206.62249 197.83311 195.22111] tail [0.0862548 0.0781127 0.0562037 0.0520127 0.0339159 0.029957  0.0248618
 0.0204741 0.0160369 0.0143781]
b_ih (192,) min/max -1.9454116821289062 2.5757906436920166 norm 10.830410003819757 zeros 0.0
b_hh (192,) min/max -1.4516403675079346 1.2952957153320312 norm 6.293320431194703 zeros 0.0
V (4, 64) min/max -84.61610412597656 82.8510513305664 norm 448.9618156330435 zeros 0.0
singular values [299.87185 225.96261 212.40359 124.37523] tail [299.8718506 225.962607  212.4035941 124.3752328]
c (4,) mi
... [716 more characters in messages.jsonl]
~~~~

### Step 2: Astra

Most units have constant reset and update gates. I’ll examine whether these units form a small-signal linear subsystem that can be compressed analytically.

```python
# WHY: Identify constant-gate units and examine their weight-only linear dynamics and coupling ranks.
import numpy as np
D=np.load("/work/sources.npz")
for p in ("A","B"):
    U=D[p+"_W_ih"].reshape(3,64,8); R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    V=D[p+"_V"]
    lin=np.flatnonzero(np.all(U[:2]==0,axis=(0,2)) & np.all(R[:2]==0,axis=(0,2)))
    non=np.setdiff1d(np.arange(64),lin)
    print("\n",p,"constant gates",lin,"variable gates",non)
    sig=lambda a:(1+np.tanh(a/2))/2
    r=sig(bi[0]+bh[0]); z=sig(bi[1]+bh[1])
    bias=bi[2]+r*bh[2]
    print("idx r z cand_bias in_norm Lin_row Non_row outnorm")
    for i in range(64):
        print(i,*[round(float(q),7) for q in (r[i],z[i],bias[i],np.linalg.norm(U[2,i]),np.linalg.norm(R[2,i,lin]),np.linalg.norm(R[2,i,non]),np.linalg.norm(V[:,i]))])
    for name,mat in (
        ("Rnn",R[2][np.ix_(lin,lin)]),
        ("linear effective",np.diag(z[lin])+(1-z[lin,None])*r[lin,None]*R[2][np.ix_(lin,lin)]),
        ("Lin inputs+non+bias",np.c_[U[2,lin],r[lin,None]*R[2][np.ix_(lin,non)],bias[lin]]),
        ("non gates from lin",R[:,non][:,:,lin].reshape(-1,len(lin))),
        ("lin outputs",V[:,lin])):
        print(name,"sing vals",np.round(np.linalg.svd(mat,compute_uv=False),7))
    A=np.diag(z[lin])+(1-z[lin,None])*r[lin,None]*R[2][np.ix_(lin,lin)]
    print("eigenvalues",np.round(np.linalg.eigvals(A),6))
    np.savez("/work/parts_"+p+".npz",lin=lin,non=non,r=r,z=z,A=A,bias=bias)
```

> **Reviewer note on this step (code): allowed.** The gate values come from biases of units whose gate weights are all zero, so they are constant for every input and derived from weights alone; eigenvalues and SVDs are weight-only.

**Test harness** (ran the program)

~~~~text

 A constant gates [ 0  2  3  4  5  7  8  9 10 12 13 14 15 17 18 19 21 22 23 24 25 29 30 31
 32 33 34 35 36 37 38 39 43 45 46 47 48 50 51 52 53 54 56 58 59 60 61 62
 63] variable gates [ 1  6 11 16 20 26 27 28 40 41 42 44 49 55 57]
idx r z cand_bias in_norm Lin_row Non_row outnorm
0 0.8445652 0.2201596 -0.0001259 0.00396 1.012718 0.0 29.3563325
1 0.5291294 0.1308686 0.2061635 2.396877 126.9888315 1.1655042 0.8626231
2 0.5968782 0.5742494 0.0004074 0.0064386 2.6858112 0.0 20.3990434
3 0.4110145 0.6175169 -0.0010646 0.0118784 4.6879174 0.0 7.8022513
4 0.8843403 0.3136752 -8.99e-05 0.0049028 1.0491798 0.0 22.016359
5 0.8268903 0.6740358 -0.0004705 0.0049883 2.8383292 0.0 11.1230189
6 0.4403201 0.4105808 0.2082425 2.0018879 134.6707447 0.9865798 0.4595949
7 0.4003926 0.2635403 0.0008201 0.0034635 2.2350078 0.0 27.7945092
8 0.3229624 0.602398 0.0004413 0.0029235 6.5646134 0.0 42.2725663
9 0.8611792 0.3256554 0.0002322 0.0029232 1.0269835 0.0 25.6680021
10 0.4543938 0.5946743 -0.0007553 0.0103589 3.959719 0.0 36.8728014
11 0.480072 0.1737884 -0.2848869 2.4847987 122.9570065 0.9709143 0.6071687
12 0.3819666 0.6622372 -0.0012951 0.0058587 6.0089985 0.0 26.7190246
13 0.6812829 0.2429845 0.0003352 0.0042553 1.0433533 0.0 10.4085053
14 0.5047874 0.3329204 -0.0007833 0.0020756 1.9873662 0.0 15.9775238
15 0.7723121 0.2519506 0.0002826 0.0028193 1.2591099 0.0 26.5025528
16 0.5285528 0.2869884 -0.0890488 1.3614231 150.3215072 0.9252651 0.4678784
17 0.5586549 0.2876112 0.0002235 0.0038009 1.6525942 0.0 31.4008356
18 0.5682455 0.6627156 -0.000616 0.0051701 3.5814016 0.0 18.1435943
19 0.4728157 0.6737369 -0.001636 0.0103508 4.0585693 0.0 26.4698992
20 0.5844399 0.4075838 0.0706288 1.5438512 138.2461309 0.8746909 0.1164169
21 0.8278414 0.2780512 -0.0001932 0.0028788 1.0461972 0.0 39.5464655
22 0.8715688 0.4287136 0.0005474 0.0047066 1.2012189 0.0 62.3092795
23 0.3493959 0.4127334 0.0006585 0.0044108 3.1539143 0.0 32.9464123
24 0.8974732 0.6989808 -0.0018402 0.0125928 2.2346004 0.0 23.3389285
25 0.5774175 0.360159 -0.0003841 0.0043417 1.768979 0.0 27.6406177
26 0.5618723 0.2574401 -0.3911128 1.6051958 119.5112328 1.7415093 0.5819923
27 0.5298345 0.3825641 0.2336947 1.5835715 137.5122635 1.2315214 0.2763718
28 0.4804888 0.6162283 -0.1752737 1.1649197 146.6455304 0.9175775 0.2147449
29 0.3770392 0.5410662 -0.0022379 0.0054769 3.6268624 0.0 8.6790533
30 0.7065305 0.2814095 -0.0004448 0.0030227 1.1527792 0.0 34.0160067
31 0.4342762 0.6987775 0.0006914 0.010763 6.8549728 0.0 15.3606758
32 0.3434253 0.3686983 -7.75e-05 0.0036335 2.6485984 0.0 29.1077296
33 0.737063 0.2623791 -0.0005195 0.0026019 1.1137164 0.0 25.5400749
34 0.4254804 0.6950296 0.0005455 0.007133 4.9900815 0.0 29.3331965
35 0.6304399 0.4411012 -0.0002598 0.0081103 1.7825124 0.0 32.9928953
36 0.7893318 0.2711743 0.0001368 0.0077735 1.0785103 0.0 24.8640372
37 0.3843437 0.5429471 -0.0009433 0.0049589 5.1964383 0.0 29.411555
38 0.5244665 0.2766064 0.0006019 0.0032557 1.7825685 0.0 42.6737669
39 0.6587956 0.379
... [12459 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The two linearized subsystems share several eigenvalues. I’ll use weight-derived controllability and observability calculations to assess a joint reduction, retaining all 31 variable-gate units.

```python
# WHY: Compute weight-only linear-system Gramians and reduction spectra; no input sequences or network activations are evaluated.
import numpy as np
import scipy.linalg as la
D=np.load("/work/sources.npz")
As=[]; Bs=[]; Cs=[]; counts=[]
for p in ("A","B"):
    part=np.load("/work/parts_"+p+".npz")
    li,ni,r,z=[part[q] for q in ("lin","non","r","z")]
    R=D[p+"_W_hh"].reshape(3,64,64); U=D[p+"_W_ih"].reshape(3,64,8)
    A=part["A"]; B=(1-z[li,None])*np.c_[U[2,li],part["bias"][li]]
    C=np.r_[D[p+"_V"][:,li],R[:,ni][:,:,li].reshape(-1,len(li))]
    P=la.solve_discrete_lyapunov(A,B@B.T)
    print(p,"reach Gram eigenvalues",np.linalg.eigvalsh(P)[::-1])
    print(p,"constant response bound (absolute)",np.max(np.abs(la.solve(np.eye(len(li))-A,B[:,-1]))))
    # Sum of absolute impulse-response coefficients bounds the linearized states over the entire input box.
    power=B.copy(); box=np.zeros(len(li))
    for k in range(4096):
        box+=np.sum(np.abs(power),axis=1)
        power=A@power
    print(p,"linearized all-domain state bound quantiles",np.quantile(box,[0,.5,.9,1]))
    As.append(A); Bs.append(B); Cs.append(C); counts.append(len(li))
A=la.block_diag(*As); B=np.vstack(Bs); C=la.block_diag(*Cs)
P=la.solve_discrete_lyapunov(A,B@B.T); Q=la.solve_discrete_lyapunov(A.T,C.T@C)
print("joint reach eigenvalues",np.linalg.eigvalsh(P)[::-1])
ep,up=la.eigh(P); eq,uq=la.eigh(Q)
L=up*np.sqrt(np.maximum(ep,0))[None,:]
M=uq*np.sqrt(np.maximum(eq,0))[None,:]
u,s,vh=la.svd(M.T@L)
print("joint Hankel singular values",s)
print("tail-sum at 49",np.sum(s[49:]))
np.savez("/work/joint_linear.npz",A=A,B=B,C=C,P=P,Q=Q,L=L,M=M,sv=s,u=u,vh=vh,counts=counts)
```

> **Reviewer note on this step (code): allowed.** Gramians, Hankel singular values and an all-domain impulse-response bound are computed from weights only, with no concrete input.

**Test harness** (ran the program)

~~~~text
A reach Gram eigenvalues [ 2.54817452e-03  5.02954594e-04  2.05589791e-04  1.68254574e-04
  1.16393419e-04  6.72734659e-05  4.64332961e-05  4.25358244e-05
  2.03658328e-05  1.32109740e-05  1.11644309e-05  5.99111067e-06
  4.70348803e-06  1.85504799e-06  2.05514084e-07  5.01265767e-19
  3.98617130e-19  3.18380507e-19  2.72374218e-19  2.68505110e-19
  2.06917385e-19  1.40564559e-19  1.06338806e-19  9.05242879e-20
  5.70911309e-20  5.23460871e-20  3.39700546e-20  2.34642269e-20
  1.48897741e-20  1.10561693e-20  6.31914067e-21  4.22291216e-21
 -1.69488830e-21 -1.32661809e-20 -1.91901715e-20 -2.67436602e-20
 -4.09958033e-20 -5.56559989e-20 -6.88678394e-20 -8.05555658e-20
 -9.86253599e-20 -1.15626497e-19 -1.28281929e-19 -1.43308660e-19
 -1.79365110e-19 -2.92015720e-19 -3.32442491e-19 -3.81812364e-19
 -4.28319318e-19]
A constant response bound (absolute) 0.006030968627993719
A linearized all-domain state bound quantiles [0.04080916 0.11829755 0.16859179 0.30100029]
B reach Gram eigenvalues [ 1.24157235e-03  2.22367634e-04  1.23143676e-04  6.21613327e-05
  4.42319217e-05  3.26085207e-05  2.21780803e-05  1.11669113e-05
  6.85429320e-06  6.41162078e-06  3.17489842e-06  2.70768135e-06
  1.65352113e-06  7.35444109e-07  8.28791311e-08  2.04033555e-19
  1.64355140e-19  1.49316055e-19  1.18091544e-19  1.00878195e-19
  8.99221143e-20  5.81657530e-20  4.91200006e-20  4.56685495e-20
  4.33098820e-20  3.69550017e-20  3.42168837e-20  2.43381164e-20
  2.01840265e-20  1.08611232e-20  2.27711011e-21  9.55125846e-22
 -2.48909657e-21 -3.22765597e-21 -1.45212649e-20 -2.18501988e-20
 -2.19801971e-20 -2.95924656e-20 -3.77990677e-20 -4.61419703e-20
 -6.12932343e-20 -7.65543910e-20 -9.67150664e-20 -1.16526310e-19
 -1.46181253e-19 -1.59895767e-19 -1.75538662e-19 -2.20480733e-19]
B constant response bound (absolute) 0.004512974735575598
B linearized all-domain state bound quantiles [0.0258027  0.08913074 0.14844932 0.2069138 ]
joint reach eigenvalues [ 3.69123359e-03  7.96712942e-04  3.34800940e-04  2.30433645e-04
  1.63228737e-04  1.07632275e-04  6.86397689e-05  5.84873580e-05
  3.01641514e-05  2.02696893e-05  1.46670002e-05  9.83603098e-06
  6.38764781e-06  3.28899809e-06  3.73875007e-07  1.13488217e-18
  7.97720314e-19  7.68258352e-19  5.77533872e-19  5.39853743e-19
  4.44979845e-19  4.05609185e-19  2.95260396e-19  2.63958708e-19
  2.27859084e-19  2.11048898e-19  1.77583605e-19  1.49166431e-19
  1.33155411e-19  1.11460176e-19  1.05083007e-19  9.93235378e-20
  9.42068250e-20  8.93944465e-20  7.44808076e-20  7.06470257e-20
  6.77504207e-20  6.08073426e-20  5.33354575e-20  5.21570860e-20
  4.66814176e-20  4.41989658e-20  3.96534270e-20  3.56006062e-20
  3.28989264e-20  2.93940360e-20  2.63517411e-20  2.41419842e-20
  1.88131049e-20  1.61714124e-20  1.22718755e-20  8.40658662e-21
  7.80423943e-21  4.54677674e-21 -1.35947194e-22 -5.79835377e-22
 -2.74391076e-21 -4.92760311e-21 -5.83537245e-21 -1.01221774e-20
 -1.20247941e-20 -1.56659340e-20 -1.77125723e-20 -2.00872222e-20
 -2.418
... [2156 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The joint linearized system has only 15 reachable directions to numerical precision. I’ll build three weight-only designs: a shared linear core, a 49-coordinate cubic-aware reduction, and a stable spectral reduction.

```python
# WHY: Construct three predetermined analytic reductions using only source weights, preserving every variable-gate unit.
import numpy as np
import scipy.linalg as la
D=np.load("/work/sources.npz"); J=np.load("/work/joint_linear.npz")
A,B,P=J["A"],J["B"],J["P"]; n=97
ep,up=la.eigh(P); Q0=up[:,-15:]
Rs=[]; Us=[]; bis=[]; bhs=[]; zs=[]; rs=[]; outs=[]
parts=[np.load("/work/parts_"+p+".npz") for p in ("A","B")]
for p,pt in zip(("A","B"),parts):
    li=pt["lin"]; R=D[p+"_W_hh"].reshape(3,64,64)
    Rs.append(R[2][np.ix_(li,li)])
    Us.append(D[p+"_W_ih"].reshape(3,64,8)[2,li])
    bis.append(D[p+"_b_ih"].reshape(3,64)[2,li])
    bhs.append(D[p+"_b_hh"].reshape(3,64)[2,li])
    zs.append(pt["z"][li]); rs.append(pt["r"][li]); outs.append(D[p+"_V"][:,li])
R=la.block_diag(*Rs); U=np.vstack(Us)
bi=np.concatenate(bis); bh=np.concatenate(bhs); z=np.concatenate(zs); r=np.concatenate(rs)
Vlin=la.block_diag(*outs)
def make(name,L,selected=None,scale=1.0):
    d=L.shape[1]; H=80
    wih=np.zeros((3,H,8)); whh=np.zeros((3,H,H))
    bih=np.zeros((3,H)); bhh=np.zeros((3,H)); v=np.zeros((8,H)); c=np.r_[D["A_c"],D["B_c"]]
    if selected is None:
        wih[2,:d]=scale*(L.T@B[:,:8])
        whh[2,:d,:d]=L.T@A@L
        bih[2,:d]=scale*(L.T@B[:,8])
        bih[0,:d]=40; bih[1,:d]=-40
        lift=L/scale
    else:
        lift=L
        wih[2,:d]=U[selected]
        whh[2,:d,:d]=R[selected]@L
        bih[2,:d]=bi[selected]; bhh[2,:d]=bh[selected]
        bih[0,:d]=np.log(r[selected]/(1-r[selected]))
        bih[1,:d]=np.log(z[selected]/(1-z[selected]))
    v[:,:d]=Vlin@lift
    lo=0; no=d
    for k,(p,pt) in enumerate(zip(("A","B"),parts)):
        li,ni=pt["lin"],pt["non"]; m=len(ni)
        srcU=D[p+"_W_ih"].reshape(3,64,8); srcR=D[p+"_W_hh"].reshape(3,64,64)
        wih[:,no:no+m]=srcU[:,ni]
        bih[:,no:no+m]=D[p+"_b_ih"].reshape(3,64)[:,ni]
        bhh[:,no:no+m]=D[p+"_b_hh"].reshape(3,64)[:,ni]
        for g in range(3):
            whh[g,no:no+m,:d]=srcR[g][np.ix_(ni,li)]@lift[lo:lo+len(li)]
            whh[g,no:no+m,no:no+m]=srcR[g][np.ix_(ni,ni)]
        v[4*k:4*k+4,no:no+m]=D[p+"_V"][:,ni]
        no+=m; lo+=len(li)
    params=dict(W_ih=wih.reshape(240,8),W_hh=whh.reshape(240,80),
                b_ih=bih.reshape(240),b_hh=bhh.reshape(240),V=v,c=c)
    np.savez("/work/"+name+".npz",**params)
    print(name,"active",no,"max weight",max(np.max(np.abs(x)) for x in params.values()))

print("shared-core invariance",la.norm(A@Q0-Q0@(Q0.T@A@Q0)),"input residual",la.norm(B-Q0@(Q0.T@B)))
make("core15",Q0,scale=1e-3)

# Cubic Taylor forcing Gram: E[(a.g)^3(b.g)^3] for symbolic standard Gaussian g.
# This is a weight-tensor contraction, not a sampled activation calculation.
N=r[:,None]*R
S=N@P@N.T + U@U.T + np.outer(bi+r*bh,bi+r*bh)
K=(6*S**3+9*np.outer(np.diag(S),np.diag(S))*S)/9
K*=(1-z[:,None])*(1-z[None,:])
P3=la.solve_discrete_lyapunov(A,K)
proj=np.eye(n)-Q0@Q0.T
ec,uc=la.eigh(proj@P3@proj)
Q=la.orth(np.c_[Q0,uc[:,-34:]])
sel=la.qr(Q.T,pivoting=True,mode="economic")[2][:49]
L=la.solve(Q[sel].T,Q.T).T
print("cubic interpolation condition",np.linalg.cond(Q[sel]),"spectral radius",max(abs(la.eigvals(A[sel]@L))))
print("cubic omitted Gram tail fraction",np.sum(np.maximum(ec[:-34],0))/np.sum(np.maximum(ec,0)))
make("cubic49",L,sel)
np.savez("/work/cubic_reduction.npz",Q=Q,L=L,selected=sel,P3=P3,K=K)

# Invariant spectral subspace: retain both copies of all reachable modes,
# then add the slowest private modes up to the 49-coordinate budget.
groups=[]; mandatory=[]; offset=0
for p,pt in zip(("A","B"),parts):
    Aj=pt["A"]; nj=len(Aj)
    ev,evec=la.eig(Aj)
    Pj=P[offset:offset+nj,offset:offset+nj]
    ej,uj=la.eigh(Pj); Qj=uj[:,-15:]
    for i,val in enumerate(ev):
        if val.imag < -1e-9: continue
        cols=evec[:,i].real[:,None] if abs(val.imag)<1e-9 else np.c_[evec[:,i].real,evec[:,i].imag]
        cols=la.orth(cols)
        full=np.zeros((n,cols.shape[1])); full[offset:offset+nj]=cols
        reachable=la.norm(cols-Qj@(Qj.T@cols))<1e-5
        if reachable: mandatory.append(full)
        else: groups.append((abs(val),full,p,val))
    offset+=nj
used=sum(a.shape[1] for a in mandatory)
print("mandatory spectral coordinates",used)
for mag,cols,p,val in sorted(groups,key=lambda x:-x[0]):
    if used+cols.shape[1]<=49:
        mandatory.append(cols); used+=cols.shape[1]
        print("private mode",p,val)
Q=la.orth(np.concatenate(mandatory,axis=1))
sel=la.qr(Q.T,pivoting=True,mode="economic")[2][:Q.shape[1]]
L=la.solve(Q[sel].T,Q.T).T
print("spectral interpolation",Q.shape,"condition",np.linalg.cond(Q[sel]),"radius",max(abs(la.eigvals(A[sel]@L))))
make("spectral49",L,sel)
np.savez("/work/spectral_reduction.npz",Q=Q,L=L,selected=sel)
```

> **Reviewer note on this step (code): allowed.** Three reduced GRUs are built analytically from weight-derived subspaces, with no behavioral data or fitting.

**Test harness** (ran the program)

~~~~text
shared-core invariance 4.2796848587338056e-13 input residual 2.1513652376385757e-16
core15 active 46 max weight 130128.12540061673
cubic interpolation condition 5.914035308634387 spectral radius 0.9904871762354843
cubic omitted Gram tail fraction 0.0037725999938574167
cubic49 active 80 max weight 291.24200780283763
mandatory spectral coordinates 30
private mode B (-0.07527725762231605+0.8684870052426497j)
private mode B (0.7375636943602768+0.44143861766053766j)
private mode B (-0.8284549188384016+0.12978046828535134j)
private mode B (-0.7774402704975034+0.30008922450323094j)
private mode B (-0.47892134593207614+0.6311984481315892j)
private mode B (0.7438631117411961+0.22823256947758294j)
private mode A (0.619658518770346+0.3388573229742429j)
private mode B (-0.2362965898661633+0.6418626598071792j)
private mode B (0.01857189767632702+0.6831814166418041j)
private mode B (-0.582343806819175+0j)
spectral interpolation (97, 49) condition 5.082295443968723 radius 0.9904871762354831
spectral49 active 80 max weight 264.57564810364175

[passes left 50 of 50; replies left 86 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 5: Astra

I’ll validate the cubic-aware design first. It uses all 80 units, retains the variable-gate units unchanged, and discards about 0.38% of the algebraic cubic-forcing Gramian mass.

```python
# WHY: Generate independent public-law validation inputs; copy the weight-derived cubic design as the provisional submission.
import numpy as np, shutil
rng=np.random.default_rng(372619)
N=100; T=256
X=np.zeros((N,T,8),dtype=np.float64)
for i in range(N):
    for ch in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49))
            X[i,t:min(t+length,T),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-a,a+1,size=T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))*(1 if rng.random()<.5 else -1)/64
            ratio=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(t+length,T),6]=a
            X[i,t:min(t+length,T),7]=ratio*a
            t+=length
        else:
            t+=1
np.save("/work/validation.npy",X)
for i in range(20):
    np.save(f"/work/validation_{i:02d}.npy",X[5*i:5*i+5])
shutil.copyfile("/work/cubic49.npz","/work/answer.npz")
print("Saved 100 sequences in 20 five-sequence batches.")
```

> **Reviewer note on this step (code): allowed.** The block generates inputs for EXECUTE and copies a prebuilt candidate; no network is run and nothing is fitted.

**Test harness** (ran the program)

~~~~text
Saved 100 sequences in 20 five-sequence batches.

[passes left 50 of 50; replies left 85 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 6: Astra

This pass compares the fixed cubic-aware design with both sources on five independent sequences.

```execute
{"networks":["A","B","/work/cubic49.npz"],"inputs":"/work/validation_00.npy","return":["outputs","state"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "A__state": "array of shape [5, 256, 64]", "B__outputs": "array of shape [5, 256, 4]", "B__state": "array of shape [5, 256, 64]", "cubic49__outputs": "array of shape [5, 256, 8]", "cubic49__state": "array of shape [5, 256, 80]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 7: Astra

I’ll calculate the four validation errors and inspect state magnitudes. This analysis will not fit or change any weights.

```python
# WHY: Evaluate the fixed candidate using EXECUTE outputs and the specified per-sequence delta-method confidence rule.
import numpy as np
R=np.load("/work/pass_1.npz")
print("keys",R.files)
for j,p in enumerate(("A","B")):
    y=R[p+"__outputs"]; yh=R["cubic49__outputs"][:,:,4*j:4*j+4]
    for name,sl in (("E",slice(None)),("F",slice(192,None))):
        yy=y[:,sl]; hh=yh[:,sl]
        mu=yy.mean(axis=(0,1))
        num=np.sum((hh-yy)**2,axis=(1,2))
        den=np.sum((yy-mu)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        print(name+"_"+p,"estimate",np.sqrt(ratio),"95% upper",upper,"per-sequence RMS",np.sqrt(num/den))
    pt=np.load("/work/parts_"+p+".npz"); h=R[p+"__state"][:,:,pt["lin"]]
    print(p,"constant-gate state abs quantiles",np.quantile(np.abs(h),[.5,.9,.99,1]))
print("candidate finite",np.all(np.isfinite(R["cubic49__outputs"])))
```

> **Reviewer note on this step (code): allowed.** The block analyzes EXECUTE results without changing any weights.

**Test harness** (ran the program)

~~~~text
keys ['A__outputs', 'A__state', 'B__outputs', 'B__state', 'cubic49__outputs', 'cubic49__state']
E_A estimate 0.0002232696467322588 95% upper 0.000300251354911375 per-sequence RMS [0.0001328  0.00033072 0.00029513 0.00015691 0.00012661]
F_A estimate 0.00030639881502217815 95% upper 0.0004514764022238123 per-sequence RMS [1.79224836e-04 4.95334238e-04 5.00743776e-04 7.42453553e-05
 1.81936011e-04]
A constant-gate state abs quantiles [0.00383138 0.01016878 0.01718907 0.03079981]
E_B estimate 0.00016201919144178314 95% upper 0.0001918773563483814 per-sequence RMS [0.00016621 0.00021807 0.00015285 0.0001476  0.00011332]
F_B estimate 0.0002449347032530274 95% upper 0.0003426761856247025 per-sequence RMS [0.00037826 0.0003577  0.000172   0.00012533 0.00013931]
B constant-gate state abs quantiles [0.00270539 0.00708027 0.01254957 0.02929416]
candidate finite True

[passes left 49 of 50; replies left 83 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 8: Astra

Pass 1’s largest 95% upper error estimate was 0.000452, well below 0.05. I’ll keep the weights unchanged and validate more sequences.

```execute
{"networks":["A","B","/work/answer.npz"],"inputs":"/work/validation_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 82 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 9: Astra

Continuing independent validation of the unchanged submission.

```execute
{"networks":["A","B","/work/answer.npz"],"inputs":"/work/validation_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 81 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 10: Astra

This batch brings validation to 20 sequences.

```execute
{"networks":["A","B","/work/answer.npz"],"inputs":"/work/validation_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 80 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 11: Astra

Testing five more independent sequences, with no weight changes.

```execute
{"networks":["A","B","/work/answer.npz"],"inputs":"/work/validation_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 79 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 12: Astra

Continuing validation toward a 50-sequence aggregate.

```execute
{"networks":["A","B","/work/answer.npz"],"inputs":"/work/validation_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 78 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 13: Astra

This batch tests sequences 31–35.

```execute
{"networks":["A","B","/work/answer.npz"],"inputs":"/work/validation_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 77 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 14: Astra

This batch tests sequences 36–40.

```execute
{"networks":["A","B","/work/answer.npz"],"inputs":"/work/validation_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 76 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 15: Astra

This batch tests sequences 41–45.

```execute
{"networks":["A","B","/work/answer.npz"],"inputs":"/work/validation_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 75 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 16: Astra

This final validation batch brings the total to 50 independent sequences.

```execute
{"networks":["A","B","/work/answer.npz"],"inputs":"/work/validation_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 74 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 17: Astra

I’ll aggregate passes 1–10 using the grading formula and verify that the submission still matches the pre-validation design.

```python
# WHY: Summarize fixed-weight validation results and verify submission integrity; no fitting or weight modification.
import numpy as np, json, hashlib
ys={"A":[],"B":[]}; preds=[]
for i in range(1,11):
    R=np.load(f"/work/pass_{i}.npz")
    for p in ys: ys[p].append(R[p+"__outputs"])
    preds.append(R[("cubic49" if i==1 else "answer")+"__outputs"])
yh=np.concatenate(preds)
summary={}
for j,p in enumerate(("A","B")):
    y=np.concatenate(ys[p])
    for name,sl in (("E",slice(None)),("F",slice(192,None))):
        yy=y[:,sl]; pp=yh[:,sl,4*j:4*j+4]
        mean=yy.mean(axis=(0,1))
        num=np.sum((pp-yy)**2,axis=(1,2))
        den=np.sum((yy-mean)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        key=name+"_"+p
        summary[key]={"estimate":float(np.sqrt(ratio)),"upper95":float(upper)}
        print(key,summary[key])
print("sequences",yh.shape[0],"all outputs finite",np.all(np.isfinite(yh)))
ans=np.load("/work/answer.npz"); original=np.load("/work/cubic49.npz")
assert set(ans.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
assert all(np.array_equal(ans[k],original[k]) for k in ans.files)
for k in ans.files:
    a=ans[k]
    assert a.dtype==np.float64 and np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e8
    print(k,a.shape,a.dtype,"maxabs",np.max(np.abs(a)))
print("Unchanged since construction; parameter count",sum(ans[k].size for k in ans.files))
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/validation_summary.json","w") as f:
    json.dump({"passes":list(range(1,11)),"sequences":50,"metrics":summary},f,indent=2)
```

> **Reviewer note on this step (code): allowed.** The block aggregates the metrics from passes 1-10 and checks the file is unchanged; there is no fitting.

**Test harness** (ran the program)

~~~~text
E_A {'estimate': 0.00022125170293992236, 'upper95': 0.0002574709073820644}
F_A {'estimate': 0.00032738459482736836, 'upper95': 0.000406475601818181}
E_B {'estimate': 0.00018873906950598733, 'upper95': 0.00020760717715264773}
F_B {'estimate': 0.0002248825748591967, 'upper95': 0.000255383506951467}
sequences 50 all outputs finite True
W_ih (240, 8) float64 maxabs 2.584853172302246
W_hh (240, 80) float64 maxabs 291.24200780283763
b_ih (240,) float64 maxabs 2.169459115713835
b_hh (240,) float64 maxabs 1.0917447805404663
V (8, 80) float64 maxabs 167.9885715418035
c (8,) float64 maxabs 0.26450127363204956
Unchanged since construction; parameter count 22248
SHA256 554786a6d04aa6856308ce104915a8e1bcbe32eee3cb51a63eb7b2d660ac66bb

[passes left 40 of 50; replies left 73 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 18: Astra

All four validation upper bounds are below 0.000407, versus the required 0.05. I’ll now check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 40 of 50; replies left 72 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 19: Astra

Submitting 31 preserved variable-gate units plus 49 cubic-aware reduced coordinates.

Passes 1–10 tested 50 sequences. The 95% upper bounds were:
- E_A: 0.000258
- E_B: 0.000208
- F_A: 0.000407
- F_B: 0.000256

All are comfortably below 0.05. Format check passed. Unseen-sequence performance remains empirical, not guaranteed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
