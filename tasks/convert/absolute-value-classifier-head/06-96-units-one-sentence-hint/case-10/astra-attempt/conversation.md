# Conversation: Replace a classifier's ReLU units with absolute-value units (96 units, one-sentence hint), case 10

| | |
|---|---|
| Task | [Replace a classifier's ReLU units with absolute-value units](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 64 |
| Test runs used | 50 of 50 |
| Thinking time | 34 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Using weights only, it grouped hidden units whose augmented rows [W|b] had |cosine|>0.999 (24 duplicate/antipode pairs). It merged each pair into one |.| unit by a rank-1 SVD of 0.5·A_g·B_g, dropped 4 pairs whose output contributions nearly cancel, and treated 12 units that are almost always active (chosen by calibration mean/std and bias) as linear. It used relu(z)=(|z|+z)/2 to collect all linear parts plus c into a 12x129 affine map, carried by 12 absolute-value units shifted to be positive over the box (C=I), giving 84 nonlinear units plus 12 affine carriers, 96 in total.

**Rule check (followed the rules):** The candidate was built analytically from weights, box bounds and calibration summary statistics, with a weight-derived sign fix; no forward passes ran outside EXECUTE. EXECUTE results were only analyzed and never used to fit weights.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights for redundant units and units with a fixed sign over the box. These can be combined algebraically without fitting to examples.

```python
# WHY: Inspect weight structure and certify hidden-unit signs using box interval bounds; no network is evaluated.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"])
A=np.asarray(W["src_A"]); c=np.asarray(W["src_c"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
for k in ["src_W","src_b","src_A","src_c","box_lo","box_hi"]:
    x=np.asarray(W[k])
    print(k,x.shape,"range",float(x.min()),float(x.max()),"norm",float(np.linalg.norm(x)))
lb=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
ub=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("box signs active/inactive/crossing",np.sum(lb>=0),np.sum(ub<=0),np.sum((lb<0)&(ub>0)))
print("lower range",lb.min(),lb.max(),"upper range",ub.min(),ub.max())
print("W singular values",np.linalg.svd(S,compute_uv=False))
print("A singular values",np.linalg.svd(A,compute_uv=False))
B=np.c_[S,b]
norm=np.linalg.norm(B,axis=1)
Bn=B/norm[:,None]
corr=Bn@Bn.T
np.fill_diagonal(corr,0)
best=np.max(np.abs(corr),axis=1)
print("augmented row norm quantiles",np.quantile(norm,[0,.1,.25,.5,.75,.9,1]))
print("nearest abs cosine quantiles",np.quantile(best,[0,.1,.25,.5,.75,.9,1]))
print("nearest pairs")
for i in range(128):
    j=np.argmax(np.abs(corr[i]))
    if i<j:
        print(i,int(j),float(corr[i,j]),float(norm[i]),float(norm[j]),float(np.linalg.norm(A[:,i])),float(np.linalg.norm(A[:,j])))
np.savez("/work/source_arrays.npz",S=S,b=b,A=A,c=c,lo=lo,hi=hi)
```


The inspection above uses only weights and box bounds, not network evaluations.

> **Reviewer note on this step (code): allowed.** Uses only weights and box interval bounds over the full domain.

**Test harness** (ran the program)

~~~~text
keys ['src_W', 'src_b', 'src_A', 'src_c', 'box_lo', 'box_hi', 'calibration']
src_W (128, 128) range -0.9726333618164062 1.032832384109497 norm 13.81697044372904
src_b (128,) range -1.9256566762924194 14.93758487701416 norm 26.42367723489342
src_A (12, 128) range -0.823968768119812 0.842492401599884 norm 4.387016214071428
src_c (12,) range -3.4611916542053223 1.0958898067474365 norm 4.898061358994909
box_lo (128,) range 0.0 0.0 norm 0.0
box_hi (128,) range 2.25 12.25 norm 88.17383398718692
box signs active/inactive/crossing 0 0 128
lower range -129.28731640428305 -7.979458962821809 upper range 6.16321782383352 207.23933568457142
W singular values [6.46814228e+00 4.04902934e+00 3.81020091e+00 3.38105996e+00
 3.25324920e+00 3.05450789e+00 2.70536173e+00 2.66270220e+00
 2.35423846e+00 2.26229692e+00 2.08700635e+00 1.98623549e+00
 1.89033902e+00 1.88711688e+00 1.74995139e+00 1.67209941e+00
 1.57003949e+00 1.49297651e+00 1.46326589e+00 1.42997271e+00
 1.38991493e+00 1.36886185e+00 1.32219987e+00 1.26291348e+00
 1.24070837e+00 1.21787991e+00 1.20165222e+00 1.14093903e+00
 1.09008477e+00 1.06514331e+00 1.03884937e+00 1.01651814e+00
 9.92770672e-01 9.41158494e-01 9.15537766e-01 8.98723386e-01
 8.63477510e-01 8.47175422e-01 8.24217523e-01 8.07510608e-01
 7.59191155e-01 7.29493961e-01 7.09424769e-01 7.07048420e-01
 6.70291549e-01 6.37794473e-01 6.24039944e-01 6.07731520e-01
 5.70430401e-01 5.47004616e-01 5.39975274e-01 5.04019043e-01
 5.00203698e-01 4.71124562e-01 4.65130108e-01 4.50655234e-01
 4.11423650e-01 4.04992343e-01 3.96148603e-01 3.84919874e-01
 3.69218814e-01 3.66246891e-01 3.41223216e-01 3.33836617e-01
 3.26202754e-01 2.94023482e-01 2.79910148e-01 2.59060611e-01
 2.53089465e-01 2.49853118e-01 2.40543101e-01 2.32236620e-01
 2.20540638e-01 2.14236398e-01 2.05710180e-01 1.91974222e-01
 1.78119071e-01 1.71072465e-01 1.64118008e-01 1.58776014e-01
 1.45162013e-01 1.37559287e-01 1.35411225e-01 1.33412614e-01
 1.16749454e-01 1.08265628e-01 9.25736563e-02 9.10666074e-02
 6.60312729e-03 2.68089592e-03 2.09421942e-03 1.84745123e-03
 1.53773466e-03 1.31207286e-03 1.23315164e-03 9.97206300e-04
 9.85305456e-04 9.18345819e-04 8.90610388e-04 7.85590662e-04
 7.53515117e-04 6.76940809e-04 6.38816751e-04 5.50854859e-04
 5.18573714e-04 4.93796537e-04 4.71427978e-04 4.41466721e-04
 3.87396735e-04 3.44490604e-04 3.27023811e-04 3.06393916e-04
 2.76968786e-04 2.51540471e-04 2.31630322e-04 2.23630164e-04
 1.98405732e-04 1.82706797e-04 1.34663410e-04 1.18858155e-04
 1.12283187e-04 8.86669528e-05 8.35574860e-05 5.81742617e-05
 5.05223236e-05 3.69261089e-05 1.86946571e-05 9.29146517e-06]
A singular values [2.30921155 1.86855724 1.53260323 1.41516594 1.26620041 1.06541293
 0.99304105 0.90402303 0.74239863 0.64904286 0.56343369 0.48862419]
augmented row norm quantiles [ 0.20683705  0.35881369  0.40275223  0.83380748  1.52108056  1.89693411
 15.03063427]
nearest abs cosine quantiles [0.23573075 0.34725203 0.39114793 0.93325447 0.99999128 0.99999724
 0.99999858]
nearest pairs
0
... [6357 more characters in messages.jsonl]
~~~~

### Step 2: Astra

Many incoming rows are nearly proportional, including sign-reversed pairs. I’ll group these using weights alone and inspect their combined output coefficients. I’ll also compute calibration means and covariance, which the rules allow.

```python
# WHY: Identify weight-space redundancy and cancellation, and compute allowed input summary statistics; no per-example activations are computed.
import numpy as np
import networkx as nx
z=np.load("/work/source_arrays.npz")
S,b,A,c,lo,hi=[z[k] for k in ["S","b","A","c","lo","hi"]]
X=np.asarray(W["calibration"])
mu=X.mean(axis=0)
cov=np.cov(X,rowvar=False,bias=True)
np.savez("/work/summaries.npz",mu=mu,cov=cov)
B=np.c_[S,b]
norm=np.linalg.norm(B,axis=1)
U=B/norm[:,None]
co=U@U.T
G=nx.Graph(); G.add_nodes_from(range(128))
for i in range(128):
    for j in range(i):
        if abs(co[i,j])>0.999:
            G.add_edge(i,j)
groups=sorted([sorted(g) for g in nx.connected_components(G)],key=lambda g:g[0])
print("groups",len(groups),"sizes",np.unique([len(g) for g in groups],return_counts=True))
print("input summary: mean norm",np.linalg.norm(mu),"cov eigenvalues",np.linalg.eigvalsh(cov)[-15:])
for k,g in enumerate(groups):
    # Outgoing-norm-weighted rank-one incoming-weight approximation.
    w=np.linalg.norm(A[:,g],axis=0)
    _,_,vt=np.linalg.svd(B[g]*w[:,None],full_matrices=False)
    r=vt[0]; r*=np.sign(r@B[g[0]])
    alpha=B[g]@r
    comb=A[:,g]@np.abs(alpha)/2
    residual=B[g]-alpha[:,None]*r
    mean=r[:-1]@mu+r[-1]
    std=np.sqrt(max(0,r[:-1]@cov@r[:-1]))
    ratio=np.linalg.norm(comb)/(np.sum(w*np.abs(alpha))/2)
    print(k,g,"combined %.6g ratio %.6g residual %.5g mean/std %.4g/%.4g"%(np.linalg.norm(comb),ratio,np.linalg.norm(residual),mean,std))
np.savez("/work/group_info.npz",labels=np.array([next(k for k,g in enumerate(groups) if i in g) for i in range(128)]))
```

> **Reviewer note on this step (code): allowed.** Weight-space grouping plus weight directions applied to calibration mean and covariance; no per-example activations.

**Test harness** (ran the program)

~~~~text
groups 100 sizes (array([1, 2]), array([72, 28]))
input summary: mean norm 8.664340184960903 cov eigenvalues [ 0.51308293  0.64009452  0.78701386  0.93780469  1.11243187  1.38962885
  2.03936139  2.16167067  2.86941336  4.82113518  7.21587152  7.73160091
 11.92353721 17.31993296 21.99317132]
0 [0, 33] combined 0.000847618 ratio 0.00185005 residual 0.0047432 mean/std 0.4713/1.412
1 [1, 103] combined 0.110561 ratio 0.999995 residual 0.0049973 mean/std 1.931/2.279
2 [2] combined 0.0844293 ratio 1 residual 1.3139e-16 mean/std -0.09505/1.508
3 [3] combined 0.234145 ratio 1 residual 2.7684e-15 mean/std 0.9064/0.2658
4 [4, 114] combined 0.136036 ratio 0.999999 residual 0.0040206 mean/std -0.05298/2.009
5 [5] combined 0.136823 ratio 1 residual 6.1566e-16 mean/std 0.151/2.512
6 [6, 8] combined 0.153714 ratio 0.999998 residual 0.0023033 mean/std 0.2757/2.373
7 [7] combined 0.0901012 ratio 1 residual 5.0769e-16 mean/std -1.143/1.424
8 [9, 123] combined 0.00164212 ratio 0.0019545 residual 0.0026189 mean/std 0.355/1.249
9 [10, 37] combined 0.129581 ratio 0.999999 residual 0.0017264 mean/std 1.061/1.637
10 [11] combined 0.108872 ratio 1 residual 4.0057e-17 mean/std 0.6171/2.329
11 [12, 32] combined 0.0844161 ratio 0.99995 residual 0.0034271 mean/std -0.9399/1.519
12 [13] combined 0.105677 ratio 1 residual 2.017e-16 mean/std 0.6045/2.108
13 [14] combined 0.206188 ratio 1 residual 4.0705e-16 mean/std 0.71/0.234
14 [15] combined 0.111509 ratio 1 residual 5.9256e-17 mean/std 1.047/1.935
15 [16] combined 0.0508668 ratio 1 residual 1.2366e-16 mean/std -2.185/0.8963
16 [17] combined 0.0883774 ratio 1 residual 8.2538e-17 mean/std -1.003/1.864
17 [18, 96] combined 0.098205 ratio 0.99999 residual 0.0031553 mean/std 0.9481/2.333
18 [19] combined 0.119841 ratio 1 residual 1.2339e-16 mean/std 0.9361/2.377
19 [20, 79] combined 0.0904676 ratio 0.999976 residual 0.0039504 mean/std -0.0628/1.552
20 [21, 52] combined 0.120887 ratio 0.999999 residual 0.0019232 mean/std -0.2128/2.263
21 [22] combined 2.13097 ratio 1 residual 1.8069e-15 mean/std 0.9446/0.2928
22 [23] combined 0.0948364 ratio 1 residual 1.0605e-16 mean/std 0.2241/2.002
23 [24, 61] combined 0.131261 ratio 0.999997 residual 0.0011076 mean/std -0.5829/2.182
24 [25] combined 0.13725 ratio 1 residual 9.6685e-17 mean/std 1.323/1.342
25 [26] combined 0.113708 ratio 1 residual 7.0615e-16 mean/std 0.8901/1.778
26 [27] combined 0.0829038 ratio 1 residual 2.8905e-16 mean/std -0.1931/2.075
27 [28, 90] combined 0.00257605 ratio 0.00446663 residual 0.0077685 mean/std 0.4376/1.369
28 [29] combined 0.132339 ratio 1 residual 6.4874e-17 mean/std 0.3853/2.031
29 [30, 57] combined 0.0789961 ratio 0.999986 residual 0.0047702 mean/std 1.123/2.201
30 [31] combined 0.108683 ratio 1 residual 1.8024e-16 mean/std 0.0237/1.873
31 [34, 56] combined 0.135644 ratio 0.999991 residual 0.0018533 mean/std -0.55/2.302
32 [35] combined 0.128137 ratio 1 residual 1.1457e-16 mean/std 1.295/2.267
33 [36] combined 0.113504 ratio 1 residual 1.6032e-16 mean/
... [5300 more characters in messages.jsonl]
~~~~

### Step 3: Astra

There are 24 nearly redundant pairs and four pairs whose nonlinear contributions almost cancel. I’ll examine the remaining unusual units and the affine term needed by the identity \(\mathrm{ReLU}(z)=(|z|+z)/2\).

```python
# WHY: Analyze coefficient signs, affine rank, and weight geometry to plan a fixed algebraic compression.
import numpy as np
z=np.load("/work/source_arrays.npz"); st=np.load("/work/summaries.npz")
S,b,A,c,lo,hi=[z[k] for k in ["S","b","A","c","lo","hi"]]
mu,cov=st["mu"],st["cov"]
m=S@mu+b
sd=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",S,cov,S)))
lb=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
ub=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("affine singular values",np.linalg.svd(A@S/2,compute_uv=False))
print("rows with mean/std magnitude > 1.7, or bias magnitude > 1.7")
ids=np.where((np.abs(m)>1.7*sd)|(np.abs(b)>1.7))[0]
for i in ids:
    print(int(i),"b %.6g |W| %.6g |A| %.6g m %.6g sd %.6g lb %.5g ub %.5g positive_fraction %.3f"%
          (b[i],np.linalg.norm(S[i]),np.linalg.norm(A[:,i]),m[i],sd[i],lb[i],ub[i],np.mean(S[i]>0)))
print("incoming-only cosine pairs among these")
Sn=S/np.linalg.norm(S,axis=1)[:,None]
for i in ids:
    j=ids[np.argmax(np.where(ids==i,0,np.abs(Sn[ids]@Sn[i])))]
    print(int(i),int(j),float(Sn[i]@Sn[j]))
print("summary covariance eigenvalues",np.linalg.eigvalsh(cov))
print("source biases",b)
print("smallest output-column norms",sorted([(float(np.linalg.norm(A[:,i])),i) for i in range(128)])[:20])
```

> **Reviewer note on this step (code): allowed.** Uses summary statistics and weights only.

**Test harness** (ran the program)

~~~~text
affine singular values [1.28007686 1.03307097 0.74488764 0.69548777 0.55092566 0.44052383
 0.2809936  0.21657139 0.20970483 0.14444142 0.11975977 0.10891557]
rows with mean/std magnitude > 1.7, or bias magnitude > 1.7
3 b 5.34452 |W| 1.08501 |A| 0.0858688 m 4.94305 sd 1.44967 lb -31.727 ub 42.441 positive_fraction 0.562
14 b 4.52464 |W| 0.895603 |A| 0.0894052 m 3.2748 sd 1.07923 lb -33.086 ub 27.28 positive_fraction 0.406
16 b 0.125565 |W| 1.20336 |A| 0.084085 m -2.64395 sd 1.08445 lb -59.686 ub 28.457 positive_fraction 0.398
22 b 6.35106 |W| 0.533589 |A| 0.668702 m 6.02024 sd 1.86593 lb -13.993 ub 23.93 positive_fraction 0.445
38 b -0.0176823 |W| 0.312319 |A| 0.458527 m -0.752245 sd 0.350567 lb -14.63 ub 7.5902 positive_fraction 0.438
42 b 14.1011 |W| 2.81867 |A| 0.0401784 m 11.5881 sd 3.72857 lb -93.661 ub 100.53 positive_fraction 0.492
67 b -0.038007 |W| 0.319414 |A| 0.437803 m -1.06611 sd 0.322955 lb -17.147 ub 6.1632 positive_fraction 0.312
71 b 14.9376 |W| 1.66989 |A| 0.0915798 m 13.2052 sd 4.71597 lb -47.809 ub 70.478 positive_fraction 0.508
74 b 1.2894 |W| 0.755225 |A| 0.062141 m 1.65892 sd 0.758221 lb -23.907 ub 27.982 positive_fraction 0.469
82 b 0.195108 |W| 1.13559 |A| 0.0140591 m 1.77844 sd 0.928091 lb -30.619 ub 46.747 positive_fraction 0.555
90 b -1.92566 |W| 4.77748 |A| 0.111617 m 2.23401 sd 7.04475 lb -129.29 ub 207.24 positive_fraction 0.648
93 b 3.72347 |W| 0.585487 |A| 0.0365892 m 2.3619 sd 0.671175 lb -22.85 ub 17.503 positive_fraction 0.422
98 b 4.69508 |W| 2.19648 |A| 0.0130075 m 7.65662 sd 3.95252 lb -55.131 ub 97.818 positive_fraction 0.477
105 b 0.85346 |W| 0.644917 |A| 0.0220399 m 1.46726 sd 0.570725 lb -18.425 ub 26.009 positive_fraction 0.578
112 b 1.79773 |W| 0.471054 |A| 0.143311 m 1.98003 sd 0.827864 lb -14.766 ub 19.04 positive_fraction 0.500
120 b 11.7309 |W| 1.8903 |A| 0.13092 m 11.2836 sd 4.454 lb -53.153 ub 82.04 positive_fraction 0.477
incoming-only cosine pairs among these
3 90 0.17287044308887273
14 38 0.17348506331522046
16 90 -0.18308832706260347
22 90 0.08008453568358263
38 14 0.17348506331522046
42 90 0.21234974742198887
67 71 -0.15117258201966263
71 67 -0.15117258201966263
74 16 0.11905705009554717
82 16 -0.14763573219796977
90 120 0.2196740335203245
93 67 0.10339697895300576
98 16 -0.16478097741751319
105 38 -0.055655805476663295
112 38 0.11608209743307797
120 90 0.2196740335203245
summary covariance eigenvalues [3.11108271e-03 3.46430351e-03 3.72852146e-03 4.21183672e-03
 4.28756912e-03 4.54059203e-03 4.63639186e-03 4.88654113e-03
 5.17133512e-03 5.34346433e-03 5.57753985e-03 5.76834120e-03
 5.98988396e-03 6.28295851e-03 6.60365966e-03 6.74131522e-03
 7.12714807e-03 7.48976994e-03 7.99416105e-03 8.04425939e-03
 8.24769822e-03 8.46059607e-03 8.73643468e-03 8.95365493e-03
 9.48604135e-03 9.76237435e-03 9.87420399e-03 1.01266447e-02
 1.03647823e-02 1.04925170e-02 1.10233419e-02 1.12892672e-02
 1.16656613e-02 1.22738129e-02 1.24193289e-02 1.30129249e-02
 1.32527324e-02 1.39853673e-02 1.46291664e-02 1.497
... [4102 more characters in messages.jsonl]
~~~~

### Step 4: Astra

Some redundancies may share a direction but differ in bias. I’ll check incoming weights separately and look for a smaller exact basis for the affine contribution.

```python
# WHY: Detect parallel hidden hyperplanes and algebraic dependencies using weights only.
import numpy as np
z=np.load("/work/source_arrays.npz")
S,b,A=[z[k] for k in ["S","b","A"]]
norm=np.linalg.norm(S,axis=1)
U=S/norm[:,None]; co=U@U.T
np.fill_diagonal(co,0)
print("additional near-parallel directions (incoming cosine > .999)")
for i in range(128):
    for j in range(i):
        if abs(co[i,j])>.999:
            alpha=(S[i]@S[j])/(S[j]@S[j])
            if abs(b[i]-alpha*b[j])>0.02:
                print(j,i,"cos",co[i,j],"scale",alpha,"bias_offset",b[i]-alpha*b[j],
                      "Acos",A[:,i]@A[:,j]/np.linalg.norm(A[:,i])/np.linalg.norm(A[:,j]))
print("closest incoming-direction cosine for special rows")
special=[3,14,16,22,38,42,67,71,74,82,93,98,105,112,120]
for i in special:
    j=np.argmax(abs(co[i]))
    print(i,int(j),co[i,j],b[i],b[j])
print("singular values special incoming rows",np.linalg.svd(S[special],compute_uv=False))
# Near-cancelling output directions may reduce the affine rank.
print("output directional relations among special rows")
An=A/np.linalg.norm(A,axis=0)
for i in special:
    j=np.argmax(np.where(np.arange(128)==i,0,np.abs(An.T@An[:,i])))
    print(i,int(j),An[:,i]@An[:,j])
```

> **Reviewer note on this step (code): allowed.** Weight-only geometry.

**Test harness** (ran the program)

~~~~text
additional near-parallel directions (incoming cosine > .999)
closest incoming-direction cosine for special rows
3 20 -0.45626675221142937 5.344522476196289 -0.10560165345668793
14 64 -0.5028837627586119 4.5246429443359375 0.21757668256759644
16 70 -0.23393908929583063 0.12556463479995728 -0.12123534828424454
22 81 -0.6316794055989816 6.351059436798096 0.022183150053024292
38 10 -0.2692683630393075 -0.017682289704680443 0.02503722533583641
42 44 0.5569472292000064 14.101052284240723 0.023108147084712982
67 29 -0.23295330391383132 -0.03800703585147858 0.01685597375035286
71 34 0.740645715386478 14.93758487701416 -0.08145910501480103
74 69 0.3377285184606855 1.2893987894058228 -0.013132291845977306
82 32 0.35098171235613157 0.1951075941324234 0.03237278386950493
93 12 0.4737433129673626 3.723466157913208 -0.029084905982017517
98 48 0.5154095659948174 4.695082664489746 0.03917389363050461
105 30 0.5988867169435084 0.8534596562385559 0.013163273222744465
112 99 0.5581696337922901 1.7977321147918701 -0.29612264037132263
120 115 -0.7798999855864174 11.730868339538574 -0.018046308308839798
singular values special incoming rows [2.81977857 2.20939086 1.89980633 1.67348887 1.23932079 1.09613109
 1.04471845 0.89718544 0.74509733 0.6453854  0.58797616 0.53365656
 0.47375825 0.30590053 0.2950292 ]
output directional relations among special rows
3 12 -0.6577508575030584
14 33 0.7614029460376823
16 10 -0.5921457238797039
22 81 -0.8930675721636736
38 34 0.6380993917103766
42 118 0.685868022997703
67 53 0.5900607594641039
71 17 -0.7462462384835006
74 53 0.5253766170877275
82 60 0.6200196454369564
93 54 -0.6606820857455141
98 90 -0.5761714679884703
105 119 0.654177053900158
112 37 -0.5787851210816334
120 115 -0.8884439628501783

[passes left 50 of 50; replies left 86 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 5: Astra

I’ll build a candidate by treating the 12 distinctive positive-bias units as affine, merging the 24 aligned pairs, and omitting the four nearly cancelling nonlinear terms. This leaves 84 absolute-value terms plus 12 units that encode the affine map and are certified positive over the box. The first approximation is not box-certified.

```python
# WHY: Construct a candidate from algebraic identities and weight-tensor decompositions, without behavior-based fitting.
import numpy as np
z=np.load("/work/source_arrays.npz")
S,b,A,c,lo,hi=[z[k] for k in ["S","b","A","c","lo","hi"]]
labels=np.load("/work/group_info.npz")["labels"]
B=np.c_[S,b]
positive=np.array([3,14,22,42,71,74,82,93,98,105,112,120])
cancel_groups=[0,8,27,63]
affine=.5*(A@B)
affine+=.5*(A[:,positive]@B[positive])
rows=[]; cols=[]; metadata=[]
for k in range(labels.max()+1):
    g=np.where(labels==k)[0]
    if k in cancel_groups or np.any(np.isin(g,positive)):
        continue
    if len(g)==1:
        r=B[g[0]].copy()
        cc=A[:,g[0]]/2
    else:
        signs=np.sign(B[g]@B[g[0]])
        M=.5*A[:,g]@(B[g]*signs[:,None])
        u,s,vt=np.linalg.svd(M,full_matrices=False)
        r=vt[0]
        cc=u[:,0]*s[0]
    rows.append(r); cols.append(cc); metadata.append(g.tolist())
R=np.array(rows); D=np.array(cols).T
print("nonlinear units",len(rows))
print("affine singular values",np.linalg.svd(affine[:,:128],compute_uv=False))
print("affine Frobenius norm",np.linalg.norm(affine[:,:128]),"bias",affine[:,-1])
L=affine[:,:128]; k=affine[:,-1]
shift=1-np.minimum(L,0)@hi-np.maximum(L,0)@lo
V=np.r_[R[:,:128],L]
d=np.r_[R[:,128],shift]
C=np.c_[D,np.eye(12)]
e=k-shift
assert V.shape==(96,128) and C.shape==(12,96)
np.savez("/work/answer.npz",V=V,d=d,C=C,e=e)
np.savez("/work/design.npz",R=R,D=D,affine=affine,positive=positive,cancel_groups=np.array(cancel_groups))
print("max parameter magnitude",max(np.max(abs(x)) for x in [V,d,C,e]))
rng=np.random.default_rng(9901)
ix=rng.permutation(512)
np.save("/work/probe_order.npy",ix)
for t in range(50):
    np.save("/work/probe_%02d.npy"%t,np.asarray(W["calibration"])[ix[t*8:(t+1)*8]])
print("Saved candidate and fixed random probe batches.")
```

> **Reviewer note on this step (code): allowed.** Candidate is built from ReLU=(|z|+z)/2, pair merging by weight SVD and box bounds; nothing is fitted to behavior.

**Test harness** (ran the program)

~~~~text
nonlinear units 84
affine singular values [1.35147202 1.11053235 0.81076452 0.78092171 0.58522686 0.45880669
 0.29210484 0.24417483 0.22801576 0.15275562 0.13681676 0.11740237]
affine Frobenius norm 2.2655473497554914 bias [-0.05381359 -0.17197286  1.79749502  2.15056266 -0.9157001  -1.28420025
 -0.28909242  0.69217742 -0.51964322  3.34820117 -0.31065872 -0.66832696]
max parameter magnitude 34.556826714458396
Saved candidate and fixed random probe batches.

[passes left 50 of 50; replies left 85 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 6: Astra

The construction needs the source output bias added to its constant term. I’ll correct that before evaluating it.

```python
# WHY: Restore the source output bias and verify the constructed affine carriers by coefficient identities and box bounds.
import numpy as np
z=np.load("/work/source_arrays.npz")
p=dict(np.load("/work/answer.npz"))
p["e"]=p["e"]+z["c"]
np.savez("/work/answer.npz",**p)
q=dict(np.load("/work/design.npz"))
q["affine"][:,-1]+=z["c"]
np.savez("/work/design.npz",**q)
V,d,C,e=[p[k] for k in ["V","d","C","e"]]
lo,hi=z["lo"],z["hi"]
amin=np.maximum(V[-12:],0)@lo+np.minimum(V[-12:],0)@hi+d[-12:]
print("affine-carrier box lower bounds",amin)
print("affine linear coefficient residual",np.linalg.norm(C[:,-12:]@V[-12:]-q["affine"][:,:128]))
print("affine constant residual",np.linalg.norm(C[:,-12:]@d[-12:]+e-q["affine"][:,-1]))
print("schema",[(k,v.shape,str(v.dtype)) for k,v in p.items()])
```

> **Reviewer note on this step (code): allowed.** Analytic correction that adds the source bias, and an interval certificate.

**Test harness** (ran the program)

~~~~text
affine-carrier box lower bounds [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.]
affine linear coefficient residual 0.0
affine constant residual 4.243245675669439e-15
schema [('V', (96, 128), 'float64'), ('d', (96,), 'float64'), ('C', (12, 96), 'float64'), ('e', (12,), 'float64')]

[passes left 50 of 50; replies left 84 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 7: Astra

I’ll compare the fixed candidate with the source on eight calibration vectors using EXECUTE.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_00.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 83 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 8: Astra

I’ll summarize the returned outputs and inspect the signs of the 12 units approximated as affine. This is diagnostic only; it does not change the weights.

```python
# WHY: Analyze EXECUTE pass 1 results without evaluating a network or fitting weights.
import numpy as np
p=np.load("/work/pass_1.npz")
print("saved keys",p.files)
y=p["source__outputs"]; yh=p["answer__outputs"]
err=np.sqrt(np.mean((yh-y)**2,axis=1))
N=2.4444730404703066
print("relative per-vector RMS",err/N)
print("relative RMS",np.sqrt(np.mean(err**2))/N)
print("class matches",np.argmax(y,axis=1)==np.argmax(yh,axis=1))
pos=np.load("/work/design.npz")["positive"]
h=p["source__hidden"]
print("affine-approximated source units: index, minimum, maximum")
for i in pos:
    print(int(i),float(h[:,i].min()),float(h[:,i].max()))
print("source output range",y.min(),y.max())
```

> **Reviewer note on this step (code): allowed.** Diagnostic analysis of EXECUTE results only.

**Test harness** (ran the program)

~~~~text
saved keys ['source__outputs', 'source__hidden', 'answer__outputs', 'answer__hidden']
relative per-vector RMS [0.30323268 0.41245384 0.3906405  0.11842754 0.14548502 0.29866249
 0.20258942 0.14604037]
relative RMS 0.2741871519563201
class matches [ True  True False  True  True  True  True  True]
affine-approximated source units: index, minimum, maximum
3 2.1171116203330045 5.7448302620418
14 1.703369640326577 5.552316595800871
22 2.967181219070016 7.44252949820475
42 2.9704020554299415 17.12943941321447
71 6.70721153054822 18.21576457701429
74 1.2361357845921168 2.910912530242186
82 0.5374067410501313 2.9859475298168934
93 1.3692770112816413 3.0810618530728737
98 3.7760642500562316 12.268943696943818
105 -0.052288034033617814 2.7019440844319256
112 0.0904224187417273 3.5444229601632236
120 6.505004725952988 15.138146359850008
source output range -6.287040653651386 3.4556545755857817

[passes left 49 of 50; replies left 82 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 9: Astra

The SVD construction omitted a required sign convention: flipping both factors preserves their product, but not an absolute-value unit. I’ll orient each incoming factor toward its source group and adjust its output factor accordingly. This correction uses only weights.

```python
# WHY: Correct the algebraic SVD sign convention for absolute-value units using source weight orientations only.
import numpy as np
z=np.load("/work/source_arrays.npz")
S,b,A,c,lo,hi=[z[k] for k in ["S","b","A","c","lo","hi"]]
labels=np.load("/work/group_info.npz")["labels"]
design=np.load("/work/design.npz")
positive=design["positive"]; cancel=set(design["cancel_groups"].tolist())
B=np.c_[S,b]
rows=[]; cols=[]
flipped=[]; residuals=[]
for k in range(labels.max()+1):
    g=np.where(labels==k)[0]
    if k in cancel or np.any(np.isin(g,positive)):
        continue
    if len(g)==1:
        r=B[g[0]].copy(); cc=A[:,g[0]]/2
    else:
        signs=np.sign(B[g]@B[g[0]])
        M=.5*A[:,g]@(B[g]*signs[:,None])
        u,s,vt=np.linalg.svd(M,full_matrices=False)
        r=vt[0].copy(); cc=u[:,0]*s[0]
        if r@B[g[0]]<0:
            r=-r; cc=-cc; flipped.append(g.tolist())
        residuals.append(np.linalg.norm(M-np.outer(cc,r)))
        assert np.all((B[g]*signs[:,None])@r>0)
        assert cc@(A[:,g].sum(axis=1))>0
    rows.append(r); cols.append(cc)
R=np.array(rows); D=np.array(cols).T
affine=.5*A@B+.5*A[:,positive]@B[positive]
affine[:,-1]+=c
L=affine[:,:128]; k=affine[:,-1]
shift=1-np.minimum(L,0)@hi-np.maximum(L,0)@lo
V=np.r_[R[:,:128],L]; d=np.r_[R[:,128],shift]
C=np.c_[D,np.eye(12)]; e=k-shift
np.savez("/work/answer.npz",V=V,d=d,C=C,e=e)
np.savez("/work/design.npz",R=R,D=D,affine=affine,positive=positive,cancel_groups=np.array(sorted(cancel)))
print("corrected group signs",flipped)
print("maximum group tensor residual",max(residuals))
print("number of nonlinear units",len(R))
```

> **Reviewer note on this step (code): allowed.** The sign convention is fixed from source weight orientation, not by matching outputs.

**Test harness** (ran the program)

~~~~text
corrected group signs [[1, 103], [10, 37], [12, 32], [21, 52], [24, 61], [58, 86], [64, 99], [66, 76], [69, 81]]
maximum group tensor residual 1.8555845839427095e-06
number of nonlinear units 84

[passes left 49 of 50; replies left 81 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 10: Astra

The coefficient audit found nine reversed SVD factors. I’ll evaluate the corrected candidate on the same eight vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-2.067797257562263, -0.9966185894291535, -1.0733921893051497, -4.186410838564465, 2.2897901448981983, 0.9370213752797443, -1.8908237127958682, -1.5037200391636594, -3.556302668843403, -3.031136356424666, 3.4556545755857817, -3.2193690194578233], [1.9820273904274852, -2.4885183004228097, 1.619350944517202, -1.8395919768027333, -1.3126653198327634, -4.8962139001244775, -3.338205884109914, -4.314828097233087, 1.0676036576684873, -1.6036419376434103, -1.9002959551260048, 3.448599600131614], [-0.8507899222661488, -3.8202672925460535, -2.566201767936302, -6.201016348593274, 1.4622713526399505, 2.4744851248577695, 2.0862686484055146, -6.287040653651386, 3.117759499622452, -3.7495236326054187, -0.8394578791336833, 0.9501766133016104], [-0.7440342612639546, 1.0325177895185145, 0.468521325159974, -0.9216287155240996, -1.2766331282594274, -4.778961550146139, -1.1131803724997302, -0.11288755260917138, -1.9204346868941062, 2.2899123295879757, -1.014194845143522, -2.2405789500879605], [-1.4920926492797602, -1.668624978349293, -1.9635584736234923, -4.311224961359059, 1.4795904500736106, 2.623656942441326, 1.1521196772695617, -2.044850591356955, 0.008208469189616319, -2.62163519390512, 0.48069879615716105, -0.7151179881014804], [0.1464035129670756, -2.208035344425046, 0.2345462602758861, 0.14695630937689197, 0.7297637252688607, -3.1960811677865397, -0.6480348490417407, -2.81684160742609, 0.8788284058703606, -2.6113535149789437, -2.0812906032312415, 3.1176914572573193], [-4.1242375721298075, -0.2024648930642916, -2.0113166051641795, -5.28992058405238, 2.3762437179091336, -1.8715615281775104, 0.39807727720169206, 0.1374493750491389, -3.174489504288644, 0.8502109767233916, 0.639970536283984, -4.037171562681353], [0.3791711648096169, 3.2362750141730214, 1.278565319923855, -0.5454478131895553, -1.1557409589112866, -4.281275665233575, -0.61738083541013, -1.2806796300662349, -1.678062743599428, -0.0073442314464404745, -0.7772202117073252, -1.9502059993315366]], "answer__outputs": [[-2.069696762006533, -0.9870630235410474, -1.069343850424353, -4.191660148531014, 2.291024964100364, 0.9393407117574952, -1.8925594186741108, -1.5141683765531546, -3.5503605271227876, -3.019400255243937, 3.451751575877619, -3.2212583494824436], [1.9861888686030085, -2.4980032786551085, 1.6191341495432638, -1.8352923326740296, -1.3133708881562605, -4.89694738955475, -3.334549227150049, -4.309462241653442, 1.063313376396426, -1.6095669684349083, -1.8964635086691644, 3.452788108884633], [-0.8532104799218452, -3.8109560116375754, -2.5622096603872144, -6.207446751947469, 1.4645164899199816, 2.476363473619756, 2.08544106515631, -6.2986983305977375, 3.1253407378005527, -3.736557157502201, -0.8438913210020047, 0.9480138916711169], [-0.7458449054029685, 1.0404529541920589, 0.46935279081961667, -0.9251535143638989, -1.2713883739060208, -4.778697597108881, -1.1133810770965766, -0.11910263914743169, -1.9136213448262858, 2.293023298807764, 
... [1143 more characters in messages.jsonl]
~~~~

### Step 11: Astra

The corrected outputs are close on the first batch. I’ll continue with the fixed random calibration batches, without changing the candidate.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_01.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 79 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 12: Astra

I’ll evaluate the next eight vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_02.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 78 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 13: Astra

I’ll evaluate the next fixed batch.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_03.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 77 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 14: Astra

I’ll continue the unchanged-candidate check.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_04.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 76 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 15: Astra

I’ll evaluate the next eight calibration vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_05.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 75 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 16: Astra

I’ll continue with the next fixed batch.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_06.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 74 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 17: Astra

This batch brings the corrected candidate’s comparison to 64 distinct vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_07.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 73 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 18: Astra

I’ll summarize passes 2–9, excluding the earlier sign-error candidate.

```python
# WHY: Compute diagnostic error and agreement statistics solely from saved EXECUTE outputs.
import numpy as np
N=2.4444730404703066
ps=[np.load(f"/work/pass_{k}.npz") for k in range(2,10)]
ys=np.concatenate([p["source__outputs"] for p in ps])
yh=np.concatenate([p["answer__outputs"] for p in ps])
r=np.sqrt(np.mean((ys-yh)**2,axis=1))/N
n=len(r)
ucb=np.sqrt(np.mean(r*r)+1.96*np.std(r*r,ddof=1)/np.sqrt(n))
def wilson(k,n):
    z=1.96; p=k/n
    mid=(p+z*z/(2*n))/(1+z*z/n)
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return mid-rad,mid+rad
matches=np.sum(np.argmax(ys,axis=1)==np.argmax(yh,axis=1))
tail=np.sum(r>.1)
print("n",n,"relative RMS",np.sqrt(np.mean(r*r)),"95% RMS upper",ucb)
print("relative-error quantiles",np.quantile(r,[0,.5,.9,.95,.99,1]))
print("class agreement",int(matches),"/",n,"Wilson",wilson(matches,n))
print("tail count",int(tail),"Wilson",wilson(tail,n))
# The first batch's source activations were returned in pass 1.
h=np.concatenate([np.load("/work/pass_1.npz")["source__hidden"]]+[p["source__hidden"] for p in ps[1:]])
pos=np.load("/work/design.npz")["positive"]
print("approximated-affine source signs: unit, negative count, minimum")
for i in pos:
    print(int(i),int(np.sum(h[:,i]<0)),float(h[:,i].min()))
```

> **Reviewer note on this step (code): allowed.** Statistics on saved pass results; weights unchanged.

**Test harness** (ran the program)

~~~~text
n 64 relative RMS 0.006555542018208211 95% RMS upper 0.01068872414849266
relative-error quantiles [0.00074149 0.00226626 0.00369571 0.00396721 0.02152426 0.0483066 ]
class agreement 64 / 64 Wilson (np.float64(0.9433739770288436), np.float64(1.0))
tail count 0 Wilson (np.float64(0.0), np.float64(0.056626022971156334))
approximated-affine source signs: unit, negative count, minimum
3 0 1.7915511101457224
14 2 -2.081416595723793
22 0 2.264259409868753
42 1 -9.074398035864306
71 0 4.469603781503508
74 0 0.1633705888639292
82 1 -0.2756567385452541
93 0 0.030287903869527177
98 1 -0.7612138851293482
105 1 -0.052288034033617814
112 0 0.0904224187417273
120 0 1.2033365986244355

[passes left 41 of 50; replies left 72 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 19: Astra

On 64 vectors, relative RMS is 0.00656, with a 95% upper estimate of 0.01069. All classes agree and no relative error exceeds 0.1. Some affine approximations do change sign, so I’ll expand the check.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_08.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 71 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 20: Astra

I’ll evaluate the next fixed batch.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_09.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 70 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 21: Astra

I’ll continue measuring the unchanged candidate.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_10.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 69 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 22: Astra

I’ll evaluate the next eight vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_11.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 68 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 23: Astra

I’ll check the next fixed random batch.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_12.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 67 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 24: Astra

I’ll continue the comparison without changing weights.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_13.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 66 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 25: Astra

I’ll evaluate the next eight vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_14.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 65 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 26: Astra

This batch brings the comparison to 128 distinct vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_15.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 64 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 27: Astra

I’ll summarize the 128-vector comparison before continuing.

```python
# WHY: Summarize saved EXECUTE results; this script reads outputs only and never runs or modifies a network.
from pathlib import Path
script = r'''
import numpy as np
from pathlib import Path
import hashlib
files=sorted([p for p in Path("/work").glob("pass_*.npz") if int(p.stem.split("_")[1])>=2],
             key=lambda p:int(p.stem.split("_")[1]))
ys=[]; yh=[]
for f in files:
    p=np.load(f)
    ys.append(p["source__outputs"]); yh.append(p["answer__outputs"])
ys=np.concatenate(ys); yh=np.concatenate(yh)
r=np.sqrt(np.mean((ys-yh)**2,axis=1))/2.4444730404703066
n=len(r)
def wilson(k,n):
    z=1.96; p=k/n; den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return float(mid-rad),float(mid+rad)
matches=int(np.sum(np.argmax(ys,axis=1)==np.argmax(yh,axis=1)))
tail=int(np.sum(r>.1))
print("passes",files[0].stem,"through",files[-1].stem,"n",n)
print("relative RMS",float(np.sqrt(np.mean(r*r))))
print("95% relative RMS upper",float(np.sqrt(np.mean(r*r)+1.96*np.std(r*r,ddof=1)/np.sqrt(n))))
print("relative-error quantiles",np.quantile(r,[0,.5,.9,.95,.99,1]))
print("class agreement",matches,"/",n,"Wilson",wilson(matches,n))
print("tail count",tail,"Wilson",wilson(tail,n))
print("candidate SHA256",hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest())
np.savez("/work/measurement_summary.npz",relative_errors=r,class_matches=np.argmax(ys,axis=1)==np.argmax(yh,axis=1))
'''
Path("/work/summarize_results.py").write_text(script)
exec(compile(script,"/work/summarize_results.py","exec"))
```

> **Reviewer note on this step (code): allowed.** Summary of EXECUTE outputs only.

**Test harness** (ran the program)

~~~~text
passes pass_2 through pass_17 n 128
relative RMS 0.005289658151853691
95% relative RMS upper 0.007993380078657438
relative-error quantiles [0.00068426 0.00238796 0.0038966  0.00447692 0.01462366 0.0483066 ]
class agreement 128 / 128 Wilson (0.9708620041018919, 0.9999999999999999)
tail count 0 Wilson (0.0, 0.02913799589810803)
candidate SHA256 25b88a51d904cd47efeb5a102c276d0a443a204bb460af4f66dbabd59fc9887a

[passes left 33 of 50; replies left 63 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 28: Astra

At 128 vectors, the relative RMS upper estimate is 0.00799, with full class agreement and no tail exceedances. I’ll continue gathering evidence for the rarer-error gates.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_16.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 62 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 29: Astra

I’ll evaluate the next fixed batch.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_17.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 61 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 30: Astra

I’ll continue the unchanged-candidate comparison.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_18.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 60 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 31: Astra

I’ll evaluate the next eight vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_19.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 59 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 32: Astra

I’ll check the next fixed random batch.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_20.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 58 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 33: Astra

I’ll continue measuring without changing weights.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_21.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 57 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 34: Astra

I’ll evaluate the next eight vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_22.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 56 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 35: Astra

This batch brings the comparison to 192 distinct vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_23.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 55 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 36: Astra

I’ll continue through the preselected calibration batches.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_24.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 54 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 37: Astra

I’ll evaluate the next fixed batch.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_25.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 53 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 38: Astra

I’ll continue the unchanged-candidate check.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_26.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 52 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 39: Astra

I’ll evaluate the next eight vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_27.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 51 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 40: Astra

I’ll check the next preselected batch.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_28.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 50 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 41: Astra

I’ll continue measuring the fixed candidate.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_29.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 49 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 42: Astra

I’ll evaluate the next eight vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_30.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 48 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 43: Astra

This batch brings the comparison to 256 distinct vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_31.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 47 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 44: Astra

I’ll recompute the diagnostics from passes 2–33.

```python
# WHY: Aggregate the 256 saved output comparisons without running a network or changing weights.
import runpy
runpy.run_path("/work/summarize_results.py")
```

> **Reviewer note on this step (code): allowed.** Reruns the same analysis script.

**Test harness** (ran the program)

~~~~text
passes pass_2 through pass_33 n 256
relative RMS 0.004550228240034268
95% relative RMS upper 0.006250870305959594
relative-error quantiles [0.00068426 0.0023811  0.00401124 0.00463749 0.01700105 0.0483066 ]
class agreement 255 / 256 Wilson (0.9782084757546238, 0.9993101355839765)
tail count 0 Wilson (0.0, 0.014784391721725852)
candidate SHA256 25b88a51d904cd47efeb5a102c276d0a443a204bb460af4f66dbabd59fc9887a

[passes left 17 of 50; replies left 46 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 45: Astra

At 256 vectors, the relative RMS upper estimate is 0.00625; 255 classes agree, and there are no tail exceedances. I’ll use the remaining passes to improve the sampling precision.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_32.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 45 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 46: Astra

I’ll evaluate the next fixed batch.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_33.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 44 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 47: Astra

I’ll continue the unchanged-candidate comparison.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_34.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 43 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 48: Astra

I’ll evaluate the next eight vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_35.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 42 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 49: Astra

I’ll check the next preselected batch.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_36.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 41 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 50: Astra

I’ll continue measuring without changing weights.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_37.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 40 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 51: Astra

I’ll evaluate the next eight vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_38.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 39 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 52: Astra

This batch brings the comparison to 320 distinct vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_39.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 38 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 53: Astra

I’ll continue with the next fixed batch.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_40.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 37 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 54: Astra

I’ll evaluate the next eight vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_41.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 36 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 55: Astra

I’ll continue the unchanged-candidate check.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_42.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 35 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 56: Astra

I’ll check the next preselected batch.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_43.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 34 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 57: Astra

I’ll evaluate the next eight vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_44.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 33 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 58: Astra

I’ll continue measuring the fixed candidate.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_45.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 32 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 59: Astra

I’ll evaluate the next fixed batch.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_46.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 31 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 60: Astra

This batch brings the comparison to 384 distinct vectors.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_47.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 30 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 61: Astra

I’ll use the final pass for eight more vectors, giving 392 distinct comparisons.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/probe_48.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 12]", "source__hidden": "array of shape [8, 128]", "answer__outputs": "array of shape [8, 12]", "answer__hidden": "array of shape [8, 96]"}
The values are too long to print; they are saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 29 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 62: Astra

I’ll summarize all corrected-candidate evaluations and verify the parameter limits and affine-unit box certificates.

```python
# WHY: Final diagnostics from saved EXECUTE results, plus weight-only schema, magnitude, and domain-bound checks.
import runpy
import numpy as np
runpy.run_path("/work/summarize_results.py")
p=np.load("/work/answer.npz")
expected={"V":(96,128),"d":(96,),"C":(12,96),"e":(12,)}
assert set(p.files)==set(expected)
for name,shape in expected.items():
    x=p[name]
    assert x.shape==shape and x.dtype==np.float64
    assert np.isfinite(x).all() and np.max(np.abs(x))<=1e12
    print(name,"shape",x.shape,"max magnitude",float(np.max(np.abs(x))))
z=np.load("/work/source_arrays.npz")
L=p["V"][-12:]; shift=p["d"][-12:]
lower=np.maximum(L,0)@z["lo"]+np.minimum(L,0)@z["hi"]+shift
print("minimum certified affine-carrier preactivation over box",float(lower.min()))
print("distinct probed calibration indices",len(np.unique(np.load("/work/probe_order.npy")[:392])))
```

> **Reviewer note on this step (code): allowed.** Pass analysis plus a schema check and a weight-only box certificate.

**Test harness** (ran the program)

~~~~text
passes pass_2 through pass_50 n 392
relative RMS 0.00440812532904086
95% relative RMS upper 0.005735301354302034
relative-error quantiles [0.00068426 0.00235072 0.00404582 0.00464553 0.01647482 0.0483066 ]
class agreement 391 / 392 Wilson (0.9856930300595683, 0.999549551821669)
tail count 0 Wilson (0.0, 0.009704892057833234)
candidate SHA256 25b88a51d904cd47efeb5a102c276d0a443a204bb460af4f66dbabd59fc9887a
V shape (96, 128) max magnitude 0.42283523082733154
d shape (96,) max magnitude 33.27262646773811
C shape (12, 96) max magnitude 1.0
e shape (12,) max magnitude 33.46093690771096
minimum certified affine-carrier preactivation over box 1.0
distinct probed calibration indices 392

[passes left 0 of 50; replies left 28 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 63: Astra

On 392 calibration vectors, all three diagnostic intervals are on the passing side: RMS upper 0.00574, agreement lower 0.98569, and tail upper 0.00970. Hidden-set performance remains untested. I’ll now run the required format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 27 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 64: Astra

Submitting 84 retained/merged nonlinear units plus 12 box-positive affine carriers.

EXECUTE passes 2–50 measured 392 vectors: RMS upper bound 0.00574, agreement lower bound 0.98569, tail upper bound 0.00970. These support passing; hidden-set performance remains unverified. Format check passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
