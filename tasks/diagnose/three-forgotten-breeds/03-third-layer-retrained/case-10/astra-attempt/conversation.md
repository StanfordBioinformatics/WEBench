# Conversation: Identify three breeds a classifier forgot (third layer retrained), case 10

| | |
|---|---|
| Task | [Identify three breeds a classifier forgot](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: a simple generic method solves this case |
| Rule check | followed the rules |
| Replies from Astra | 21 |
| Test runs used | 8 of 50 |
| Thinking time | 18 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver built class directions by centring fc2 and pulling them back through fc1, the spatially summed conv6, conv5 and the residual conv4 (I+0.5·C4). It then took conv3's per-channel kernel mean, projected out the components explained by a constant, the folded bias and the row norm, and treated that residual as the fine-tune's break of the bias-kernel tie. For all 560 triples it scored the cosine between the summed triple direction (projected the same way) and the negative residual; triple {6,11,13} ranked first and was confirmed by robustness variants, whitening/NNLS and a bootstrap.

**Rule check (followed the rules):** All Python blocks are weight-only computations, generation of probe inputs, or analysis of saved EXECUTE results; no forward pass was run outside EXECUTE. The submitted mask came from weight-anomaly alignment, not from fitting to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with weight statistics and cross-layer alignments, looking for a conv3 change that points to particular output units. These calculations won’t evaluate the network on inputs.

```python
# WHY: Inspect the supplied weight arrays and save a local copy for weight-only analysis.
import numpy as np, os
print(type(W))
print(list(W.keys()))
os.makedirs('/work', exist_ok=True)
np.savez('/work/weights.npz', **{k: np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, "mean", round(float(a.mean()),5), "sd",round(float(a.std()),5),
          "minmax", np.round([a.min(),a.max()],4))
```

> **Reviewer note on this step (code): allowed.** Summary statistics of the weight arrays only; no network is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) mean -0.00214 sd 0.24153 minmax [-1.2649  1.2775]
conv1_b (32,) mean -0.05711 sd 0.23373 minmax [-0.5154  0.5629]
conv2_w (64, 32, 5, 3) mean -0.004 sd 0.03289 minmax [-0.2029  0.194 ]
conv2_b (64,) mean 0.46102 sd 0.68461 minmax [-2.4961  1.9618]
conv3_w (96, 64, 3, 3) mean -0.01058 sd 0.08813 minmax [-0.549   0.3445]
conv3_b (96,) mean 0.4299 sd 0.66337 minmax [-1.5409  1.7518]
conv4_w (96, 24, 3, 3) mean -0.00287 sd 0.05364 minmax [-0.2095  0.2256]
conv4_b (96,) mean 0.19195 sd 0.90998 minmax [-2.0547  1.8491]
conv5_w (128, 96, 1, 7) mean -0.00062 sd 0.01723 minmax [-0.0952  0.0959]
conv5_b (128,) mean 0.17142 sd 0.71594 minmax [-1.4682  1.6717]
conv6_w (128, 128, 7, 1) mean -0.00093 sd 0.02802 minmax [-0.1398  0.156 ]
conv6_b (128,) mean 0.20961 sd 0.73927 minmax [-1.3101  1.9572]
attn_q (128,) mean 0.05997 sd 0.09482 minmax [-0.2985  0.2153]
fc1_w (128, 128) mean 0.00096 sd 0.06988 minmax [-0.2125  0.2575]
fc1_b (128,) mean 0.01971 sd 0.05927 minmax [-0.12    0.1383]
fc2_w (16, 128) mean -0.01373 sd 0.07828 minmax [-0.277   0.1721]
fc2_b (16,) mean -0.01339 sd 0.05377 minmax [-0.0973  0.0817]

[passes left 50 of 50; replies left 89 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 2: Astra

I’ll compare several static path-weight summaries from conv3 to the outputs, then project conv3’s means, biases, and dominant weight directions onto them.

```python
# WHY: Compute weight-only class-to-conv3 path summaries and conv3 statistics.
import numpy as np
z=np.load('/work/weights.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=z['conv3_w'].reshape(96,-1)
B=z['conv3_b']
C4=np.zeros((96,96))
t=z['conv4_w'].sum((2,3))
for g in range(4): C4[g*24:(g+1)*24,g*24:(g+1)*24]=t[g*24:(g+1)*24]
C5=z['conv5_w'].sum((2,3)); C6=z['conv6_w'].sum((2,3))
F1=z['fc1_w']; F2=z['fc2_w']
def normrow(a):
    return a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-12)
summ={}
for kind in ['signed','possum','sumpos','abs']:
    if kind=='signed':
        L1=F1; L5=C5; L6=C6; L4=np.eye(96)+.5*C4
    elif kind=='possum':
        L1=np.maximum(F1,0); L5=np.maximum(C5,0); L6=np.maximum(C6,0); L4=np.eye(96)+np.maximum(C4,0)
    elif kind=='sumpos':
        L1=np.maximum(F1,0)
        L5=np.maximum(z['conv5_w'],0).sum((2,3))
        L6=np.maximum(z['conv6_w'],0).sum((2,3))
        L4=np.eye(96)
        t=np.maximum(z['conv4_w'],0).sum((2,3))
        for g in range(4):L4[g*24:(g+1)*24,g*24:(g+1)*24]+=t[g*24:(g+1)*24]
    else:
        L1=np.abs(F1); L5=np.abs(C5); L6=np.abs(C6); L4=np.eye(96)+np.abs(C4)
    D=F2@L1@L6@L5@L4
    D-=D.mean(0)
    D=normrow(D)
    summ[kind]=D
    vals=np.array([D@B,D@A.mean(1),np.linalg.norm(D@A,axis=1), D@np.linalg.norm(A,axis=1)]).T
    print('\n',kind,': class | bias | mean | projected norm | row norm')
    print(np.column_stack([np.arange(16),vals]))
u,s,v=np.linalg.svd(A,full_matrices=False)
print('\nconv3 singular values',s[:25])
print('leading components: mean, bias, row norms correlation')
print(np.array([[np.corrcoef(u[:,i],x)[0,1] for x in [A.mean(1),B,np.linalg.norm(A,axis=1)]] for i in range(8)]))
for kind,D in summ.items():
    print('\n',kind, 'class vs top three left singular directions')
    print(np.column_stack([np.arange(16), D@u[:,:3]]))
np.savez('/work/static.npz',**summ,A=A,B=B,C4=C4,C5=C5,C6=C6)
```

> **Reviewer note on this step (code): allowed.** Path products of weight matrices, projections of conv3 weights and an SVD; no input is evaluated.

**Test harness** (ran the program)

~~~~text

 signed : class | bias | mean | projected norm | row norm
[[ 0.      0.8805 -0.0052  2.8101  1.4903]
 [ 1.      1.3118 -0.0027  2.7062  0.0837]
 [ 2.      0.6776 -0.0006  2.8202 -2.6956]
 [ 3.     -2.3492  0.024   2.8047 -1.3055]
 [ 4.     -1.2349 -0.0039  2.8416  3.3515]
 [ 5.      0.1887 -0.0002  2.8609 -0.8745]
 [ 6.      2.6704 -0.029   3.2516  1.6458]
 [ 7.     -1.06    0.0117  3.1016 -0.5798]
 [ 8.      2.2532 -0.0148  2.9228  0.4383]
 [ 9.     -1.1884  0.0313  2.9434 -4.9427]
 [10.      0.8274 -0.023   2.8279  3.3739]
 [11.     -1.4713  0.013   3.0434 -1.4879]
 [12.     -0.2181  0.0131  2.7362 -2.1945]
 [13.     -1.3867 -0.0105  2.6024  3.084 ]
 [14.     -2.4494  0.0117  2.8457  1.0641]
 [15.      2.0124 -0.0052  2.8932 -0.304 ]]

 possum : class | bias | mean | projected norm | row norm
[[  0.       4.4726  -0.1048   4.0936  19.95  ]
 [  1.      -4.0124   0.1015   3.9512 -19.2552]
 [  2.       4.5593  -0.1041   4.0639  19.5903]
 [  3.       3.4119  -0.0931   3.7377  18.6128]
 [  4.       4.3453  -0.104    4.0743  19.933 ]
 [  5.      -3.8726   0.0946   3.9443 -18.1827]
 [  6.      -3.9014   0.0989   3.9201 -19.3655]
 [  7.      -4.472    0.1032   4.123  -19.6317]
 [  8.      -4.0686   0.1019   3.9723 -19.7287]
 [  9.       4.302   -0.1014   3.9737  19.4284]
 [ 10.      -4.4256   0.1039   4.0498 -19.8438]
 [ 11.      -4.5469   0.1047   4.1257 -19.958 ]
 [ 12.       4.3802  -0.1018   4.0174  19.555 ]
 [ 13.      -4.7341   0.1049   4.0657 -19.8157]
 [ 14.       3.7091  -0.0981   3.9132  19.3587]
 [ 15.       4.518   -0.0786   3.6633  14.1185]]

 sumpos : class | bias | mean | projected norm | row norm
[[  0.       4.4653  -0.1058   4.1355  20.466 ]
 [  1.      -4.3625   0.1056   4.1157 -20.4684]
 [  2.       4.5216  -0.1059   4.135   20.4494]
 [  3.       4.2256  -0.104    4.0752  20.4268]
 [  4.       4.4333  -0.1056   4.133   20.4731]
 [  5.      -4.39     0.1048   4.1213 -20.3175]
 [  6.      -4.3523   0.1047   4.0997 -20.4098]
 [  7.      -4.4965   0.1057   4.152  -20.46  ]
 [  8.      -4.3541   0.1052   4.109  -20.4549]
 [  9.       4.4628  -0.1053   4.1113  20.4125]
 [ 10.      -4.4693   0.1057   4.1265 -20.4744]
 [ 11.      -4.4929   0.1059   4.1473 -20.4858]
 [ 12.       4.5084  -0.1056   4.1286  20.4324]
 [ 13.      -4.5591   0.106    4.1314 -20.4457]
 [ 14.       4.2705  -0.1045   4.1035  20.4381]
 [ 15.       4.7523  -0.1038   4.1092  19.8755]]

 abs : class | bias | mean | projected norm | row norm
[[  0.       4.159   -0.1008   3.9903  20.4267]
 [  1.      -4.16     0.1008   3.9901 -20.4252]
 [  2.       4.1591  -0.1008   3.99    20.4237]
 [  3.       4.1701  -0.1006   3.971   20.3243]
 [  4.       4.1592  -0.1008   3.9903  20.4265]
 [  5.      -4.1609   0.1009   3.9909 -20.4292]
 [  6.      -4.1617   0.1009   3.9906 -20.4267]
 [  7.      -4.1574   0.1008   3.9896 -20.4244]
 [  8.      -4.1602   0.1008   3.9902 -20.4262]
 [  9.       4.161   -0.1008   3.9905  20.4266]
 [ 10.      -4.1591   0.1008   3.9897 -20.4237]
 [ 11.      
... [3229 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The simple path summaries are dominated by shared directions. I’ll separate spatially constant and spatially varying kernel components, and check whether any class aligns unusually strongly with conv3’s weight structure.

```python
# WHY: Examine spatial weight structure and class alignments without evaluating activations.
import numpy as np
z=np.load('/work/weights.npz'); s=np.load('/work/static.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for layer in [2,3,4,5,6]:
    w=z[f'conv{layer}_w']; b=z[f'conv{layer}_b']; a=w.reshape(len(w),-1)
    dc=w.mean((2,3),keepdims=True)
    norms=np.linalg.norm(a,axis=1)
    print('layer',layer,'norm quantiles',np.quantile(norms,[0,.1,.5,.9,1]),
          'DC energy fraction',np.sum(dc**2)*w.shape[2]*w.shape[3]/np.sum(w**2))
    print('bias vs row mean/norm',np.corrcoef(np.array([b,a.mean(1),norms])))
    print('kernel position average\n',w.mean((0,1)))
    print('kernel position SD\n',w.std((0,1)))
w=z['conv3_w']; a=w.reshape(96,-1); b=z['conv3_b']
# A weight-only nuisance projection: remove row structure shared with the folded biases and scale.
X=np.stack([np.ones(96),b,np.linalg.norm(a,axis=1)],axis=1)
mean=a.mean(1)
res=mean-X@np.linalg.lstsq(X,mean,rcond=None)[0]
# Backward class directions with repeated class centering, optional rectification, and row normalization.
def nr(x):return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
def center(x):return x-x.mean(0)
Dbase=center(z['fc2_w'])
Ds={}
for rect in [0,.25,.5,1]:
    for normcols in [False,True]:
        D=Dbase.copy()
        for M in [z['fc1_w'],s['C6'],s['C5'],np.eye(96)+.5*s['C4']]:
            if normcols:M=M/(np.linalg.norm(M,axis=0,keepdims=True)+1e-12)
            D=nr(center(D@M))
            D=nr(center(D+rect*np.abs(D)))
        Ds[f'r{rect}_n{int(normcols)}']=D
        scores=np.stack([D@res,D@mean,D@b,np.linalg.norm(D@a,axis=1),
                         np.linalg.norm(D@w.sum((2,3)),axis=1)],1)
        print('\n',rect,normcols, 'resid_mean / mean / bias / projected norm / DCnorm')
        print(np.column_stack([np.arange(16),scores]))
np.savez('/work/directions.npz',**Ds,meanres=res)
```

> **Reviewer note on this step (code): allowed.** Regression among weight-derived quantities and backward class directions built from weights only.

**Test harness** (ran the program)

~~~~text
layer 2 norm quantiles [0.4775 0.5534 0.6802 0.8883 1.0994] DC energy fraction 0.32932628215867277
bias vs row mean/norm [[ 1.     -0.9835 -0.0046]
 [-0.9835  1.     -0.0891]
 [-0.0046 -0.0891  1.    ]]
kernel position average
 [[-0.0049 -0.0044 -0.0032]
 [-0.0067 -0.0065 -0.0046]
 [-0.0055 -0.0053 -0.0034]
 [-0.0027 -0.003  -0.0026]
 [-0.0031 -0.0017 -0.0024]]
kernel position SD
 [[0.0311 0.0322 0.0311]
 [0.0332 0.0347 0.032 ]
 [0.0323 0.0351 0.0323]
 [0.0335 0.0349 0.0328]
 [0.0325 0.0328 0.032 ]]
layer 3 norm quantiles [1.6148 1.8666 2.1006 2.4117 2.9109] DC energy fraction 0.23590865545645645
bias vs row mean/norm [[ 1.     -0.6659  0.1782]
 [-0.6659  1.     -0.4369]
 [ 0.1782 -0.4369  1.    ]]
kernel position average
 [[-0.0115 -0.0077 -0.0129]
 [-0.0085 -0.0064 -0.012 ]
 [-0.0123 -0.011  -0.0129]]
kernel position SD
 [[0.0874 0.0911 0.0888]
 [0.0856 0.0914 0.0853]
 [0.0869 0.0881 0.0881]]
layer 4 norm quantiles [0.5564 0.6369 0.7954 0.9129 1.0342] DC energy fraction 0.3170112862022012
bias vs row mean/norm [[ 1.     -0.9905  0.0778]
 [-0.9905  1.     -0.0815]
 [ 0.0778 -0.0815  1.    ]]
kernel position average
 [[-0.006  -0.0047 -0.0075]
 [-0.0005  0.0036 -0.0005]
 [-0.0043 -0.0021 -0.0039]]
kernel position SD
 [[0.0533 0.053  0.0548]
 [0.052  0.0548 0.0541]
 [0.0507 0.0533 0.0557]]
layer 5 norm quantiles [0.2974 0.3637 0.4402 0.5263 0.6045] DC energy fraction 0.37220441263591586
bias vs row mean/norm [[ 1.     -0.9777  0.0653]
 [-0.9777  1.     -0.0667]
 [ 0.0653 -0.0667  1.    ]]
kernel position average
 [[-0.0002 -0.0003 -0.0008 -0.001  -0.0008 -0.0004 -0.0008]]
kernel position SD
 [[0.0161 0.0163 0.0172 0.0182 0.0184 0.0171 0.0171]]
layer 6 norm quantiles [0.6588 0.7224 0.8145 0.9676 1.1022] DC energy fraction 0.3468810353727937
bias vs row mean/norm [[ 1.     -0.9844  0.0648]
 [-0.9844  1.     -0.0532]
 [ 0.0648 -0.0532  1.    ]]
kernel position average
 [[-0.0004]
 [-0.0013]
 [-0.0018]
 [-0.0026]
 [-0.0008]
 [-0.    ]
 [ 0.0004]]
kernel position SD
 [[0.0301]
 [0.0293]
 [0.0281]
 [0.0274]
 [0.0268]
 [0.0266]
 [0.0275]]

 0 False resid_mean / mean / bias / projected norm / DCnorm
[[ 0.      0.0038 -0.006   0.9405  2.82    4.5903]
 [ 1.      0.0048 -0.0033  1.3742  2.7018  4.5288]
 [ 2.     -0.0032 -0.001   0.6565  2.8222  4.9036]
 [ 3.      0.003   0.0225 -2.2373  2.7893  4.4838]
 [ 4.     -0.0015 -0.0044 -1.2542  2.8356  4.7683]
 [ 5.     -0.0012 -0.0006  0.1931  2.8677  5.4274]
 [ 6.     -0.0053 -0.029   2.6396  3.2544  6.2377]
 [ 7.      0.0009  0.0111 -1.0392  3.1029  5.1284]
 [ 8.      0.0011 -0.0155  2.3134  2.9244  4.9302]
 [ 9.      0.0055  0.0311 -1.1921  2.9417  4.7849]
 [10.     -0.0066 -0.0239  0.8412  2.8272  5.2682]
 [11.     -0.0023  0.0124 -1.4449  3.0417  4.9224]
 [12.      0.0039  0.013  -0.2152  2.7382  4.412 ]
 [13.     -0.009  -0.0109 -1.3777  2.5801  3.9711]
 [14.     -0.0016  0.0112 -2.4172  2.8359  4.5704]
 [15.      0.0075 -0.0057  2.0702  2.8932  5.0078]]

 0 True resid_mean / mean / bias / projected norm / DC
... [6173 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The unchanged layers have a strong bias–kernel-mean relationship; conv3 departs from it. I’ll treat that departure as a possible fine-tuning footprint and compare its direction with all 560 three-breed sets.

```python
# WHY: Compare a weight-derived conv3 anomaly with class path directions; no behavior data are fitted.
import numpy as np, itertools
z=np.load('/work/weights.npz'); ds=np.load('/work/directions.npz'); st=np.load('/work/static.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
a=z['conv3_w'].reshape(96,-1); b=z['conv3_b']; m=a.mean(1)
for l in [2,3,4,5,6]:
    w=z[f'conv{l}_w'].reshape(len(z[f'conv{l}_b']),-1)
    bias=z[f'conv{l}_b']; rowsum=w.sum(1)
    coef=np.linalg.lstsq(np.stack([np.ones(len(bias)),rowsum],1),bias,rcond=None)[0]
    print('bias vs sum: layer',l,'intercept/slope',coef)
print('head row norms',np.linalg.norm(z['fc2_w'],axis=1))
print('head biases',z['fc2_b'])
comb=np.array(list(itertools.combinations(range(16),3)))
for key in ['r0_n0','r0_n1','r0.5_n0','r1_n0']:
    D=ds[key]
    nuisance=np.stack([np.ones(96),b,np.linalg.norm(a,axis=1)],1)
    P=np.eye(96)-nuisance@np.linalg.pinv(nuisance)
    Dc=D@P; r=P@m
    Dc/=np.linalg.norm(Dc,axis=1,keepdims=True)
    print('\n',key,'anomaly cosine',np.round(-Dc@r/np.linalg.norm(r),3))
    K=Dc@Dc.T
    for ridge in [.03,.1,.3,1]:
        coef=np.linalg.solve(K+ridge*np.eye(16),-Dc@r)
        print('ridge',ridge,'top',np.argsort(-coef)[:8], 'coeff',np.round(coef*1000,2))
    sums=Dc[comb].sum(1)
    cs=-(sums@r)/(np.linalg.norm(sums,axis=1)*np.linalg.norm(r))
    ii=np.argsort(-cs)[:10]
    print('best equal-weight triple alignments',[(comb[i].tolist(),round(cs[i],4)) for i in ii])
# Direct sum-versus-bias residual family, without using conv3's fitted slope.
D=ds['r0_n0']
for mu in [.1,.2,.3,.4,.5,.7,1.]:
    r=b+mu*a.sum(1)
    r-=r.mean()
    score=D@r
    print('mu',mu,'class projections',np.round(score,2),'lowest',np.argsort(score)[:6])
```

> **Reviewer note on this step (code): allowed.** Ridge fits and triple alignments use only weight-derived vectors, not behavior.

**Test harness** (ran the program)

~~~~text
bias vs sum: layer 2 intercept/slope [-0.1088 -0.297 ]
bias vs sum: layer 3 intercept/slope [-0.1943 -0.1025]
bias vs sum: layer 4 intercept/slope [-0.1641 -0.5741]
bias vs sum: layer 5 intercept/slope [-0.1001 -0.652 ]
bias vs sum: layer 6 intercept/slope [-0.0234 -0.2795]
head row norms [0.7079 0.8906 0.9047 0.883  0.6793 0.9677 1.0246 0.9879 0.954  0.8455 0.9823 0.9786 0.7788 0.9469 0.8729 0.899 ]
head biases [-0.0016  0.0305  0.0247 -0.0172 -0.027  -0.048   0.0391  0.0001 -0.0753 -0.0973 -0.0741 -0.0907  0.0817  0.0021  0.0762 -0.0372]

 r0_n0 anomaly cosine [-0.079 -0.1    0.067 -0.064  0.032  0.024  0.115 -0.018 -0.024 -0.116  0.137  0.048 -0.08   0.194  0.035 -0.162]
ridge 0.03 top [11 13  6  5  4  8 15 14] coeff [ -9.02  -3.59  -2.84 -17.94   0.9    1.9   13.65 -11.36   0.23  -1.53  -2.9   23.64  -4.31  16.32  -1.23  -1.11]
ridge 0.1 top [11 13  6  2 10  8  4  5] coeff [ -4.32  -7.6    2.58 -13.01   0.18  -0.25   7.27  -5.29   0.44  -2.69   2.4   12.86  -1.48  12.8   -2.08  -1.47]
ridge 0.3 top [13 11  6 10  2  8  4  5] coeff [-2.73 -6.5   2.75 -8.33  0.14 -0.42  4.44 -2.57  0.7  -2.19  3.69  6.78 -0.46  8.77 -1.67 -2.24]
ridge 1 top [13 10 11  6  2  8  4  5] coeff [-1.49 -3.41  1.55 -3.81  0.16 -0.06  2.54 -0.95  0.37 -1.47  2.7   2.67 -0.42  4.62 -0.67 -2.23]
best equal-weight triple alignments [([6, 11, 13], np.float64(0.3285)), ([5, 10, 13], np.float64(0.2519)), ([6, 10, 13], np.float64(0.2391)), ([2, 10, 13], np.float64(0.2376)), ([6, 7, 13], np.float64(0.2288)), ([4, 6, 11], np.float64(0.2231)), ([10, 12, 13], np.float64(0.2194)), ([2, 6, 13], np.float64(0.2144)), ([6, 9, 13], np.float64(0.2102)), ([10, 11, 13], np.float64(0.2069))]

 r0_n1 anomaly cosine [-0.079 -0.095  0.048 -0.063  0.016  0.002  0.103  0.011 -0.011 -0.084  0.147  0.071 -0.099  0.217  0.03  -0.204]
ridge 0.03 top [11 13  6  4  8  5  9  2] coeff [-10.99  -2.35  -2.27 -18.16   2.71   1.96  13.35 -11.58   2.43   1.33  -3.27  24.42  -3.42  16.11  -3.75  -5.54]
ridge 0.1 top [13 11  6  2 10  8  4  9] coeff [ -5.94  -7.01   2.7  -13.66   0.71  -0.19   7.35  -4.75   1.95  -0.19   2.65  12.53  -0.68  13.05  -3.07  -4.91]
ridge 0.3 top [13 11  6 10  2  8  4 12] coeff [-3.7  -6.23  2.85 -8.82  0.11 -0.49  4.59 -2.04  1.64 -0.47  3.93  6.5  -0.04  9.19 -2.07 -4.63]
ridge 1 top [13 10 11  6  2  8  4  5] coeff [-1.89 -3.31  1.57 -3.97 -0.04 -0.21  2.58 -0.58  0.82 -0.63  2.83  2.69 -0.43  4.98 -0.82 -3.44]
best equal-weight triple alignments [([6, 11, 13], np.float64(0.3473)), ([5, 10, 13], np.float64(0.2728)), ([6, 9, 13], np.float64(0.2702)), ([2, 10, 13], np.float64(0.262)), ([6, 7, 13], np.float64(0.2561)), ([6, 10, 13], np.float64(0.2476)), ([10, 11, 13], np.float64(0.2334)), ([8, 11, 13], np.float64(0.2297)), ([10, 12, 13], np.float64(0.2282)), ([2, 11, 13], np.float64(0.2224))]

 r0.5_n0 anomaly cosine [-0.037 -0.042 -0.019 -0.174  0.006  0.038  0.082  0.024 -0.008 -0.117  0.076  0.075 -0.018  0.208  0.03  -0.16 ]
ridge 0.03 top [13 12  8  5  1  7 11 14] coeff [ -2.38  
... [3162 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The strongest joint weight-only alignment is currently units 6, 11, and 13, though the evidence is not conclusive. I’ll add a fixed battery of procedural pet portraits and textures as a separate check; these are not photographs and won’t be tuned to the network’s responses.

```python
# WHY: Build a fixed, non-adaptive synthetic probe battery using general breed appearance knowledge.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(193701)
Y,X=np.mgrid[-1:1:64j,-1:1:64j]
def field(scale):
    t=gaussian_filter(rng.normal(size=(64,64)),scale)
    return t/(t.std()+1e-9)
def ellipse(x,y,cx,cy,rx,ry):
    return ((x-cx)/rx)**2+((y-cy)/ry)**2
def tri(x,y,pts):
    signs=[]
    for k in range(3):
        a=np.array(pts[k]);b=np.array(pts[(k+1)%3])
        signs.append((x-a[0])*(b[1]-a[1])-(y-a[1])*(b[0]-a[0]))
    return (np.minimum.reduce(signs)>=0)|(np.maximum.reduce(signs)<=0)
def paint(im,mask,col,texture=None):
    mask=np.clip(mask,0,1)
    c=np.asarray(col)[:,None,None]*np.ones((3,64,64))
    if texture is not None:c=c+texture[None]
    return im*(1-mask[None])+c*mask[None]
colors=[
[.55,.39,.29],[.66,.39,.18],[.65,.48,.27],[.43,.45,.48],
[.70,.49,.29],[.58,.59,.56],[.29,.21,.17],[.84,.82,.75],
[.58,.40,.23],[.72,.45,.23],[.87,.82,.71],[.89,.88,.83],
[.73,.42,.19],[.79,.73,.61],[.59,.50,.47],[.64,.44,.25]]
imgs=[];meta=[]
for variant in range(16):
  for j in range(16):
    cat=j in [2,3,5,13,14]
    rot=rng.uniform(-.18,.18);sz=rng.uniform(.85,1.25)
    x=(X*np.cos(rot)+Y*np.sin(rot)-rng.uniform(-.12,.12))/sz
    y=(-X*np.sin(rot)+Y*np.cos(rot)-rng.uniform(-.10,.12))/sz
    bg=np.array([.38,.40,.30]) if variant%2 else np.array([.55,.51,.46])
    bg=np.clip(bg+rng.normal(0,.12,3),.08,.9)
    im=np.clip(bg[:,None,None]+.13*field(7)[None]+.025*field(.4)[None],0,1)
    fur=.045*field(.45)+.035*field(2)+.035*field(5)
    col=np.clip(np.array(colors[j])+rng.normal(0,.035,3),.05,.95)
    if j in [7,8,9,11,15]:fur+=.025*field(.2)
    body=ellipse(x,y,0,.78,.62,.65)
    bm=np.clip((1-body)*10,0,1)
    im=paint(im,bm,col,fur-.05)
    rx=.43 if cat else (.43 if j in [4,9,12,15] else .52)
    ry=.47 if cat else .49
    # Ears: triangular for cats and spitz breeds, hanging for the others.
    pointed=cat or j in [4,9,11,12,15] or (j==0 and variant%2==0)
    earcol=col.copy()
    if j in [1,6,10,13]:earcol*=.4 if j!=6 else .8
    for sign in [-1,1]:
      if pointed:
        outer=tri(x,y,[(sign*.18,-.25),(sign*.47,-.75),(sign*.52,-.05)])
        inner=tri(x,y,[(sign*.28,-.27),(sign*.44,-.62),(sign*.45,-.12)])
        im=paint(im,gaussian_filter(outer.astype(float),.55),earcol,fur)
        im=paint(im,gaussian_filter(inner.astype(float),.5),earcol*.65+.08,fur*.4)
      else:
        em=np.clip((1-ellipse(x,y,sign*.46,-.02,.20,.42))*10,0,1)
        im=paint(im,em,earcol,fur)
    head=ellipse(x,y,0,-.04,rx,ry)
    hm=np.clip((1-head+.035*field(1))*10,0,1)
    shade=.045-.08*(x+.2)**2-.08*(y+.1)**2
    im=paint(im,hm,col,fur+shade)
    if j in [1,0,10,12]:
      blaze=np.exp(-(x/.12)**2)*np.exp(-((y-.10)/.55)**4)*hm
      im=paint(im,blaze*.9,[.87,.83,.74],fur)
    if j in [8,13]:
      face=np.clip((1-ellipse(x,y,0,.06,.34,.32))*6,0,1)*hm
      im=paint(im,face, col*(.32 if j==13 else .43),fur*.6)
    if j==10:
      for sign in [-1,1]:
        patch=np.clip((1-ellipse(x,y,sign*.28,-.13,.24,.31))*7,0,1)*hm
        im=paint(im,patch,[.35,.22,.12],fur)
    if j in [2,5]:
      dots=np.zeros((64,64))
      for k in range(35):
        cx,cy=rng.uniform(-.5,.5),rng.uniform(-.5,.5)
        dots=np.maximum(dots,np.exp(-ellipse(x,y,cx,cy,rng.uniform(.018,.045),rng.uniform(.025,.065))*2))
      im=paint(im,dots*.8*hm,col*.35,fur*.3)
      for k in range(3):
        stripe=np.exp(-((x-(k-1)*.10)/.025)**2)*np.exp(-((y+.32)/.13)**2)*hm
        im=paint(im,stripe*.7,col*.25)
    if j==6:
      dots=np.clip(field(.65)-.75,0,1)*bm*(1-hm)
      im=paint(im,bm*(1-hm),[.82,.81,.76],fur)
      im=paint(im,dots,[.28,.22,.18])
    if j==14:
      wrinkles=(np.sin(45*y+5*field(5))**8)*.13*hm
      im-=wrinkles[None]
    if j in [7,9,11,12,15]:
      cheek=np.clip((1-ellipse(x,y,0,.20,.35,.22))*6,0,1)*hm
      cheekcol=col*.95+.05 if j in [7,11] else np.minimum(col+.16, .95)
      im=paint(im,cheek*.7,cheekcol,fur)
    # Eyes, muzzle, nose, and mouth.
    for sign in [-1,1]:
      em=np.exp(-ellipse(x,y,sign*.205,-.13,.075,.045)*2)
      im=paint(im,em,[.055,.045,.03])
      iris=np.exp(-ellipse(x,y,sign*.205,-.13,.033,.032)*2)
      ec=[.20,.44,.56] if j==13 else ([.55,.48,.18] if cat else [.15,.10,.045])
      im=paint(im,iris,ec)
      pupil=np.exp(-ellipse(x,y,sign*.205,-.13,.011 if cat else .018,.026)*2)
      im=paint(im,pupil,[.02,.02,.02])
      glint=np.exp(-ellipse(x,y,sign*.205-.012,-.145,.008,.008)*2)
      im=paint(im,glint,[.95,.95,.90])
    muzzle=np.clip((1-ellipse(x,y,0,.18,.20 if cat else .26,.14 if cat else .20))*7,0,1)*hm
    mc=np.minimum(col+.10,.94)
    if j in [8,13]:mc=col*.35
    im=paint(im,muzzle*.7,mc,fur*.6)
    nose=np.clip((1-ellipse(x,y,0,.17,.07 if cat else .105,.045 if cat else .065))*9,0,1)
    im=paint(im,nose,[.10,.075,.065])
    mouth=np.exp(-((y-(.28+.14*np.abs(x))) /.012)**2)*np.exp(-(x/.15)**4)
    im=paint(im,mouth*.7,[.16,.12,.10])
    im=np.clip(im*(rng.uniform(.8,1.12))+rng.uniform(-.05,.05),0,1)
    im=np.stack([gaussian_filter(c,rng.uniform(.15,.65)) for c in im])
    imgs.append(((im-.5)/.25).astype(np.float32));meta.append([0,j,variant])
# Additional textures: varied spatial scales, animal-like palettes, and backgrounds.
for k in range(128):
    scale=[.35,.7,1.4,2.8,5.6,9,14,22][k%8]
    base=np.array(colors[(k//8)%16])
    common=field(scale)
    im=base[:,None,None]+rng.uniform(.08,.25)*common[None]
    im+=np.stack([.035*field(scale*1.5+.3) for _ in range(3)])
    im+=.025*field(.3)[None]
    imgs.append(((np.clip(im,0,1)-.5)/.25).astype(np.float32));meta.append([1,(k//8)%16,k%8])
imgs=np.stack(imgs);meta=np.array(meta)
np.save('/work/probe_meta.npy',meta)
for k in range(len(imgs)//16):
    np.save(f'/work/probes_{k:02d}.npy',imgs[k*16:(k+1)*16])
print('Fixed battery:',imgs.shape,'in 24 files; first 16 files are portraits, last 8 are textures.')
```

> **Reviewer note on this step (code): allowed.** Builds a fixed set of synthetic input images for EXECUTE; it computes no network output and fits nothing.

**Test harness** (ran the program)

~~~~text
Fixed battery: (384, 3, 64, 64) in 24 files; first 16 files are portraits, last 8 are textures.

[passes left 50 of 50; replies left 85 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 6: Astra

I’ll run the first fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probes_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.169336795806885, -3.5136404037475586, -1.8389334678649902, -1.5669362545013428, 3.7995307445526123, -2.093810796737671, -5.325197696685791, -6.951084136962891, -2.5400960445404053, -0.46239060163497925, -11.789661407470703, -6.581611633300781, 3.7043542861938477, -5.207704544067383, 3.129197597503662, 6.139669895172119], [3.1324477195739746, 2.4269134998321533, -0.8410342931747437, -7.108834743499756, -0.12007978558540344, -7.41776180267334, -9.009806632995605, -5.095949649810791, -0.762066662311554, 9.0556640625, -5.678228855133057, -4.946059703826904, 5.538720607757568, -7.747353553771973, -7.40278959274292, 2.2536818981170654], [0.07429596036672592, -0.08356164395809174, 2.7335798740386963, -1.1177122592926025, 0.060604993253946304, 0.5702767968177795, -0.9611704349517822, -3.040374279022217, -1.006630539894104, 0.9706863164901733, -3.1641860008239746, -3.733144521713257, 1.3599387407302856, -3.4303996562957764, -1.218428373336792, 0.03261407092213631], [-0.9982075095176697, -3.8683676719665527, 1.652475118637085, 2.640014886856079, 0.25229284167289734, 6.8386311531066895, 1.2738149166107178, -2.735346555709839, -4.31528377532959, -2.366629123687744, -8.258599281311035, -4.824106693267822, -1.2881238460540771, -4.35843563079834, 1.4907865524291992, -3.938438653945923], [1.3382591009140015, -0.0889049544930458, 2.976815938949585, -4.290739059448242, 0.13700240850448608, -1.214586615562439, -3.49373722076416, -5.441768646240234, -0.938880443572998, 4.014702796936035, -5.00519323348999, -5.16106653213501, 4.562939643859863, -6.237404823303223, -4.243408679962158, 0.9812170267105103], [-1.7486993074417114, -4.1315484046936035, 4.732914447784424, -1.8363478183746338, 0.7255461812019348, 10.237947463989258, 4.4843525886535645, -6.031213283538818, -6.538664817810059, -4.194299697875977, -9.642273902893066, -8.728954315185547, 0.1312231719493866, -7.576109886169434, -0.16482038795948029, -4.682651042938232], [-0.44781824946403503, -4.019077777862549, 5.834149360656738, -0.16965948045253754, -0.21916958689689636, 8.280534744262695, 6.067840576171875, -7.0546956062316895, -3.117095470428467, -4.867259502410889, -9.433890342712402, -9.764537811279297, -0.9955471158027649, -7.6625142097473145, -1.7327960729599, -3.0604639053344727], [-0.4155803322792053, -2.1594889163970947, 0.44960495829582214, -0.0948844701051712, 0.5545188784599304, 1.5565953254699707, -0.31811758875846863, -1.2662479877471924, -1.263625144958496, -0.1257249116897583, -3.0440189838409424, -1.7549771070480347, 0.6640788316726685, -1.4889652729034424, -0.3094399571418762, -0.5413686633110046], [0.42692264914512634, -1.8097505569458008, 2.2010953426361084, 1.877419114112854, -0.5239672660827637, 2.0435259342193604, 1.5643665790557861, -3.6271615028381348, 1.226174235343933, -0.3494468331336975, -6.154162883758545, -5.178106307983398, -1.0550153255462646, -3.61159086227417, -1.2614625692367554, 0.10788789391517639], [1.57
... [2379 more characters in messages.jsonl]
~~~~

### Step 7: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probes_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7633620500564575, 0.3540042042732239, 0.45402592420578003, -1.2905070781707764, 1.2173898220062256, -1.270294427871704, -2.8996448516845703, -2.507906436920166, -2.0420050621032715, 0.20906561613082886, -3.506082057952881, -3.022479295730591, 0.680781364440918, -3.891730308532715, -0.0987558513879776, 3.6363723278045654], [1.3343816995620728, 0.07528696209192276, 1.7357287406921387, -2.281329393386841, 0.5409880876541138, -2.027916193008423, -2.4676616191864014, -4.6710710525512695, 0.031113401055336, 1.5920029878616333, -4.346101760864258, -5.1053032875061035, 1.517429232597351, -3.3650197982788086, -1.4459296464920044, 3.759291887283325], [0.22573043406009674, 0.8709298968315125, 3.643883228302002, -2.875364303588867, -0.7071749567985535, -0.13025259971618652, 0.14908966422080994, -4.358608722686768, 0.33191215991973877, 1.222655177116394, -2.783902168273926, -5.13465690612793, 1.4230974912643433, -4.486506462097168, -3.6611318588256836, 0.7144503593444824], [-2.440624713897705, -7.931131839752197, 0.15291163325309753, 5.135867118835449, -0.7825297117233276, 7.245218276977539, -2.3432178497314453, -0.15926101803779602, -7.7813262939453125, -1.8006762266159058, -10.229317665100098, -1.2854472398757935, -2.3864388465881348, -3.098733425140381, 3.1292507648468018, -6.313998222351074], [2.2982239723205566, -0.33697745203971863, 1.0934381484985352, -2.3456649780273438, 1.0113520622253418, -2.5239760875701904, -5.724963665008545, -4.221969127655029, -1.4988895654678345, 3.506195545196533, -5.904501914978027, -3.8564929962158203, 2.1797075271606445, -4.779784202575684, -1.2289516925811768, 4.785350799560547], [0.5492895245552063, 0.05922181159257889, 0.17962686717510223, -2.292329788208008, -0.9118664264678955, -1.0952855348587036, -1.0594003200531006, -0.01007938478142023, -0.3779158592224121, 1.4272139072418213, -1.511004090309143, -1.0008165836334229, 1.5959725379943848, -2.9152541160583496, -2.9873733520507812, -0.8958024382591248], [0.3090255856513977, -0.36892029643058777, 8.713432312011719, -7.411954402923584, 0.023035254329442978, 6.32279109954834, 9.527631759643555, -11.592251777648926, -3.3988888263702393, -5.808091640472412, -6.9141435623168945, -14.444442749023438, 1.0312939882278442, -11.729589462280273, -5.26863956451416, -1.3937221765518188], [0.8232100605964661, -0.41709643602371216, -2.308483362197876, -1.0182883739471436, -0.3551013171672821, -1.635462760925293, -1.5088876485824585, 1.8898547887802124, -0.7345821261405945, 0.3574930727481842, -1.1391215324401855, -0.3106585741043091, -0.10965041071176529, -3.451615333557129, -2.471043109893799, -0.5514571070671082], [-0.9593458771705627, -3.540520191192627, 5.5584397315979, 1.5348150730133057, 0.42793136835098267, 5.334573268890381, 1.214440107345581, -6.360358715057373, -3.883054733276367, -3.920792579650879, -9.040447235107422, -7.162984371185303, -0.9765554070472717, -4.742576599121094, 1.361321210861206, -0.1559
... [2378 more characters in messages.jsonl]
~~~~

### Step 8: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probes_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.55753231048584, -0.2916718125343323, -0.6298196315765381, -3.378899574279785, 1.6795027256011963, -2.674670457839966, -5.834601879119873, -2.8007476329803467, -2.3142898082733154, 3.4535770416259766, -4.324106216430664, -2.1971845626831055, 2.9183311462402344, -5.502074241638184, -0.9614595770835876, 2.7838261127471924], [1.7336103916168213, 2.326352119445801, -0.5660573840141296, -4.89877462387085, -0.025207873433828354, -6.1601080894470215, -6.6545000076293945, -3.228097677230835, -0.5792688727378845, 6.577748775482178, -2.8546195030212402, -3.63122296333313, 3.0648884773254395, -5.144702911376953, -4.889190673828125, 1.0381165742874146], [-0.5400684475898743, 1.459151268005371, 8.647006034851074, -6.607301712036133, -0.14282122254371643, 2.4021499156951904, 1.9053744077682495, -8.425359725952148, -1.8995275497436523, -0.9625582695007324, -4.0436224937438965, -9.569000244140625, 2.553558111190796, -8.690547943115234, -6.043605327606201, 2.1866884231567383], [-0.8225610852241516, -5.1264495849609375, -1.3469243049621582, 4.449406623840332, -1.7062039375305176, 2.6116745471954346, -3.5855937004089355, 2.9247701168060303, -5.079461574554443, -0.5488914251327515, -6.264657974243164, 1.7166175842285156, -2.5529885292053223, -2.9009523391723633, 0.5920823812484741, -2.4997708797454834], [1.5859843492507935, 0.8360105156898499, 0.1542588323354721, -3.874783992767334, -0.011279072612524033, -4.337770462036133, -4.987453460693359, -3.3423867225646973, 0.08173374831676483, 5.549588203430176, -3.393002510070801, -3.626840353012085, 3.462322235107422, -4.491910934448242, -4.133292198181152, 0.23112542927265167], [-1.1037713289260864, -4.106489658355713, 3.7711985111236572, 1.019046664237976, -1.1497658491134644, 6.686054229736328, 2.654536724090576, -3.6797733306884766, -2.7902581691741943, -1.623167872428894, -7.823334693908691, -4.178075790405273, -0.3443457782268524, -5.600797653198242, -1.1460877656936646, -1.8133354187011719], [1.8199654817581177, -1.7051604986190796, 0.3860410749912262, -2.629077434539795, 0.057742271572351456, 1.9024866819381714, 7.840224742889404, -3.670835256576538, 2.142611503601074, -5.922294616699219, -2.4425454139709473, -8.721043586730957, -2.344679832458496, -6.058201313018799, -4.9138875007629395, -0.899326503276825], [0.4393013119697571, -0.8908277153968811, -0.547662615776062, -1.2537710666656494, -0.33279532194137573, -2.985395669937134, -5.220150470733643, -0.7833447456359863, -0.46178877353668213, 4.155050277709961, -2.964864492416382, -1.3070183992385864, 1.1087734699249268, -2.966451406478882, -2.9985883235931396, 0.6776634454727173], [2.069093942642212, 0.5849963426589966, -0.13749855756759644, -4.365230083465576, -2.5481350421905518, -7.031563758850098, -0.8751258850097656, -5.063892364501953, 7.3397088050842285, 4.7651047706604, -3.844691038131714, -8.679218292236328, -0.8450219035148621, -5.093138217926025, -8.882365226745605, 4.497312545776367]
... [2390 more characters in messages.jsonl]
~~~~

### Step 9: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probes_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6004915833473206, 0.9729419350624084, 0.5635005831718445, -0.8320348858833313, 0.030512575060129166, -0.432149201631546, 0.27453288435935974, -0.41363972425460815, -0.5952923893928528, -0.9033526182174683, -0.16546177864074707, -2.363049030303955, -0.6016728281974792, -2.3469696044921875, -1.3134269714355469, 0.07457271218299866], [2.3318896293640137, 1.7873761653900146, -0.5808711051940918, -5.036644458770752, -1.7767391204833984, -6.527078628540039, -4.913838863372803, -3.236816644668579, 2.1365606784820557, 6.66615104675293, -4.1189422607421875, -4.940667629241943, 2.2561404705047607, -6.288161277770996, -7.785289764404297, 2.669140100479126], [0.21805071830749512, -0.6441863179206848, 1.5899133682250977, 0.9584115147590637, -0.25187447667121887, 1.6521183252334595, 0.9249838590621948, -1.8351727724075317, -0.4227495789527893, -0.7545774579048157, -3.349486827850342, -3.286997079849243, -0.7118549346923828, -2.749413013458252, -0.28255611658096313, -0.835181713104248], [-0.5601795315742493, -3.873448371887207, -0.5506144165992737, 6.358680248260498, -0.9103965163230896, 0.5736759305000305, -4.605618953704834, -0.303060919046402, -2.272106409072876, 0.4526611566543579, -7.2995195388793945, -0.3315619230270386, -2.861501693725586, -1.301904320716858, 1.7788276672363281, -0.8172733187675476], [3.7351925373077393, 0.828009307384491, 0.68851637840271, -6.406903266906738, -0.635331928730011, -4.499665260314941, -4.996922016143799, -5.90844202041626, 0.39643657207489014, 5.792686462402344, -6.8158111572265625, -5.989802360534668, 4.731287479400635, -8.569212913513184, -7.121098041534424, 4.227372646331787], [-0.6453359127044678, -3.356578826904297, 1.1699652671813965, -1.2684341669082642, -0.8173569440841675, 4.691822052001953, 0.7400147914886475, -0.2629412114620209, -4.211277008056641, -0.10982489585876465, -4.749670028686523, -0.9320956468582153, 1.1748943328857422, -5.017313003540039, -1.6932785511016846, -2.7539069652557373], [2.2070765495300293, 1.3074302673339844, 1.3833527565002441, -4.810129165649414, 0.611589252948761, 1.1836498975753784, 5.6977057456970215, -4.883310794830322, -1.506218433380127, -4.4041666984558105, -2.3500921726226807, -7.735133647918701, 0.7810978293418884, -6.966281414031982, -2.894890785217285, -1.196234107017517], [-0.70430588722229, -6.107714653015137, -1.8184483051300049, -0.35643449425697327, -1.0883877277374268, 2.594257354736328, -4.217816352844238, 3.6179425716400146, -7.549414157867432, 1.4783918857574463, -5.107422351837158, 3.3132882118225098, 0.29485824704170227, -5.109449863433838, -1.6057631969451904, -4.751636028289795], [1.6129319667816162, -0.79764324426651, 2.132307291030884, -1.6739461421966553, -1.6693567037582397, -3.4551446437835693, -0.5762882232666016, -5.304224491119385, 5.778157711029053, 3.4150381088256836, -5.404366493225098, -7.667009353637695, -1.4988629817962646, -4.673092842102051, -5.593532562255859, 4.347388744354248]
... [2393 more characters in messages.jsonl]
~~~~

### Step 10: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probes_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.1447038650512695, 0.4898560345172882, 0.7206590175628662, -5.279551982879639, -0.2891606390476227, -3.9564707279205322, -5.605209827423096, -4.262726783752441, -0.3649103045463562, 6.222083568572998, -4.932514190673828, -4.297028064727783, 4.535915374755859, -6.563776969909668, -5.907129764556885, 1.9839742183685303], [2.089735507965088, 4.311520576477051, 1.1261732578277588, -6.973098278045654, -1.7523369789123535, -5.987076759338379, -1.9554609060287476, -4.663336277008057, 1.6540756225585938, 3.501677989959717, -1.8260822296142578, -7.319087982177734, 1.7896190881729126, -8.130464553833008, -9.057184219360352, 3.338435411453247], [-0.10539591312408447, 0.894449770450592, 3.250537157058716, -2.5894851684570312, -0.029919978231191635, 1.2160273790359497, 1.607892632484436, -3.465120553970337, -1.3427469730377197, -0.7114606499671936, -1.7747950553894043, -4.838371753692627, 0.910907506942749, -4.196389675140381, -2.14638614654541, -0.5578227043151855], [-0.2692728638648987, -2.2835333347320557, 1.2570888996124268, -0.03266756236553192, 0.29292500019073486, 5.021327018737793, 2.474277973175049, -2.1203842163085938, -3.145292043685913, -2.4047489166259766, -4.9947123527526855, -4.342250347137451, -0.25108450651168823, -4.123720169067383, -0.15534968674182892, -3.07193922996521], [2.3744025230407715, -2.2506446838378906, -1.2087321281433105, -2.7781822681427, 2.3432226181030273, -3.684751272201538, -7.704955577850342, -4.446497440338135, -2.6390480995178223, 4.357996940612793, -6.376598358154297, -3.8321754932403564, 4.823685169219971, -2.900740146636963, 1.0249873399734497, -0.5989322662353516], [-1.4988936185836792, -4.301734447479248, 4.302279949188232, -2.076613426208496, 0.02615341916680336, 9.355683326721191, 4.622725009918213, -5.511425495147705, -5.592023849487305, -3.641263961791992, -8.584271430969238, -7.387645244598389, 0.9470385313034058, -7.223913192749023, -1.3333418369293213, -4.052750110626221], [0.03805437311530113, 0.1436501145362854, 7.925382137298584, -4.493027687072754, 0.6345440745353699, 3.515584707260132, 3.593503713607788, -9.404007911682129, -3.3168373107910156, -3.583054542541504, -5.647665500640869, -9.88325023651123, 0.6823891401290894, -7.188363552093506, -2.0616374015808105, 1.4037621021270752], [0.20329856872558594, 0.3935026228427887, -1.3027913570404053, -3.930586099624634, 1.010547399520874, -3.60243558883667, -5.247968673706055, -0.4879000782966614, -3.1500935554504395, 3.4361014366149902, 0.45320749282836914, -0.5731196999549866, 2.0442721843719482, -3.723322868347168, -2.7444326877593994, -2.7677011489868164], [1.039016842842102, 0.32841137051582336, 2.1937599182128906, -2.620861053466797, -2.0368831157684326, -4.517087459564209, -1.042433500289917, -5.06504487991333, 6.226115703582764, 4.470107555389404, -4.258391380310059, -7.859766483306885, -0.643763542175293, -4.261610984802246, -7.170909404754639, 2.2949845790863037], [3.389817237854004
... [2352 more characters in messages.jsonl]
~~~~

### Step 11: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probes_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6405981183052063, -2.464869976043701, 2.2574145793914795, -0.3764079511165619, 0.16017162799835205, 1.1974586248397827, -1.3860827684402466, -3.384657382965088, -1.049469232559204, 0.27757543325424194, -6.597804069519043, -3.757577657699585, 1.6565192937850952, -4.228575706481934, -0.7781021595001221, 2.734261989593506], [2.8948705196380615, 3.8843536376953125, 0.6625927090644836, -7.429849624633789, -2.0822460651397705, -6.253810882568359, -2.9077043533325195, -4.743439197540283, 1.4372825622558594, 4.210320472717285, -3.344616651535034, -7.379749774932861, 2.1485049724578857, -9.400230407714844, -10.413143157958984, 5.61028528213501], [-0.2170870155096054, -2.1036489009857178, 6.5636515617370605, -1.8159441947937012, 0.8721107840538025, 3.3079888820648193, -0.8234249353408813, -8.454394340515137, -2.976914644241333, -0.7384363412857056, -8.910359382629395, -8.374770164489746, 2.0447680950164795, -6.022102355957031, 0.346532940864563, 1.4352267980575562], [-2.9101624488830566, -6.865280628204346, 3.4131457805633545, 4.197214126586914, 0.8742890357971191, 9.466294288635254, -0.24453967809677124, -5.0962748527526855, -7.576530933380127, -4.708841323852539, -12.555302619934082, -6.362067699432373, -1.3279260396957397, -3.8101906776428223, 4.508800029754639, -4.761923313140869], [1.8635812997817993, 1.5183995962142944, -0.10242486000061035, -4.109179973602295, 1.554750919342041, -3.524418592453003, -5.794914722442627, -3.5692014694213867, -2.171731472015381, 4.072906494140625, -3.021080255508423, -2.899993658065796, 3.2818655967712402, -4.811039924621582, -2.3238205909729004, 1.6951063871383667], [-1.3006460666656494, -5.735579967498779, 1.4486510753631592, 2.3478071689605713, 0.6032328009605408, 8.461649894714355, 1.6498405933380127, -2.7430953979492188, -5.32916259765625, -3.343193531036377, -9.506914138793945, -5.057326316833496, -0.7917801737785339, -4.50728702545166, 1.6431347131729126, -3.596885919570923], [0.5401537418365479, 2.560572862625122, 8.354633331298828, -7.4962005615234375, -0.2524872124195099, 1.5168851613998413, 5.273935794830322, -10.00989055633545, -1.1804118156433105, -2.8229169845581055, -4.068841934204102, -12.268939971923828, 1.399800181388855, -10.063398361206055, -6.425934791564941, 1.3609596490859985], [0.5102676153182983, -0.6526196002960205, -2.7081618309020996, -2.8598921298980713, -1.4939019680023193, -3.472722291946411, -4.646764278411865, 3.6860835552215576, -2.992949962615967, 2.3531970977783203, -0.7138462066650391, 2.1632933616638184, -0.03331921994686127, -4.529209136962891, -4.18153715133667, -1.5020138025283813], [0.7261176705360413, 0.360745906829834, 2.0471432209014893, -1.7479902505874634, -1.0595827102661133, -1.5594182014465332, -0.3377154469490051, -3.0998644828796387, 2.460352659225464, 1.6905041933059692, -2.581756591796875, -4.6125168800354, -0.17847761511802673, -3.402040958404541, -4.098580360412598, 2.515505790710449], [1.06118059
... [2370 more characters in messages.jsonl]
~~~~

### Step 12: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probes_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.9251437783241272, -1.7230684757232666, 5.072773456573486, -2.6857237815856934, 1.4315354824066162, 2.982332706451416, -0.05939576029777527, -6.535956382751465, -2.907853603363037, -1.4947422742843628, -6.951056480407715, -6.231062412261963, 1.5707072019577026, -5.845141887664795, -0.05128684639930725, 4.032843112945557], [1.3660956621170044, 3.1806068420410156, 0.7117809653282166, -4.200841426849365, 0.4851973354816437, -3.025024175643921, -1.121709942817688, -3.2865164279937744, -0.9215039610862732, -0.920077919960022, -0.40394917130470276, -5.303207874298096, 0.41209307312965393, -4.813220024108887, -3.635178565979004, 3.390132188796997], [0.0996064618229866, 0.5409507155418396, 4.393204689025879, -3.8584656715393066, -0.2984132468700409, 0.1241658478975296, -0.860400915145874, -4.9180426597595215, -0.46221309900283813, 1.8450449705123901, -3.1740291118621826, -5.3075690269470215, 2.5627684593200684, -5.283971786499023, -4.102590560913086, 0.8639168739318848], [-1.1997610330581665, -5.384289264678955, -0.8605659604072571, 8.501216888427734, -1.9655401706695557, 2.1012065410614014, -4.435725212097168, 0.37368103861808777, -2.8693153858184814, -0.27541542053222656, -9.154531478881836, 0.5254179239273071, -3.945815086364746, -2.208815574645996, 1.1430575847625732, -1.0148978233337402], [0.16865992546081543, -1.2221832275390625, 1.4369561672210693, 1.001797080039978, 1.809322476387024, 0.28155484795570374, -2.900019645690918, -3.494180202484131, -2.9004786014556885, -1.1119500398635864, -5.0928778648376465, -3.630167245864868, 0.4628499746322632, -1.8045990467071533, 3.195709228515625, 1.469278335571289], [0.46154966950416565, -1.1806964874267578, 3.5742270946502686, -3.727647304534912, -0.3180459439754486, 2.2649919986724854, 0.5375711917877197, -4.308230876922607, -1.947508692741394, 0.2113267481327057, -4.7166948318481445, -4.24821662902832, 3.3689799308776855, -5.844793319702148, -3.4073314666748047, 0.4575464427471161], [2.2172656059265137, -0.9107609391212463, 4.4687628746032715, -4.884212970733643, 0.42223674058914185, 3.484619379043579, 8.298643112182617, -8.272668838500977, -1.8505873680114746, -6.974118709564209, -4.937493324279785, -11.03145980834961, -0.24489834904670715, -8.491336822509766, -3.4405694007873535, -0.30111604928970337], [2.1414942741394043, -0.7848346829414368, -1.2567555904388428, -1.0338279008865356, 1.529161810874939, -2.3026888370513916, -2.2109122276306152, -2.9341843128204346, 0.8287438750267029, 1.0796864032745361, -4.639095306396484, -4.059208869934082, 1.203099250793457, -2.2497289180755615, -0.45192283391952515, 2.832042932510376], [0.7896233797073364, -0.4295269846916199, 4.453289031982422, -0.49099981784820557, 0.5633158087730408, 0.7481439709663391, 0.04080819711089134, -5.922353267669678, -1.438033938407898, -1.750908613204956, -5.63275671005249, -6.365024566650391, -0.501326858997345, -4.371728420257568, 0.2636694312095642, 2.4915907382965
... [2407 more characters in messages.jsonl]
~~~~

### Step 13: Astra

I’ll complete eight portrait variants before summarizing them.

```execute
{"networks":["source"],"inputs":"/work/probes_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.3350300788879395, 0.9615582227706909, -0.9267786145210266, -4.246236324310303, -0.7438468933105469, -4.660280704498291, -2.909008502960205, -2.616849184036255, 1.6461966037750244, 4.120246887207031, -3.4888577461242676, -4.341919422149658, 2.0972838401794434, -5.557869911193848, -5.862934589385986, 2.6802680492401123], [2.3551692962646484, 2.5284833908081055, -0.5514798164367676, -6.849596977233887, -1.5570664405822754, -8.191550254821777, -7.167023181915283, -4.4373955726623535, 1.4154773950576782, 9.195802688598633, -4.5481977462768555, -5.545605182647705, 3.884955406188965, -7.364626407623291, -8.739418983459473, 1.7789132595062256], [0.6609577536582947, 0.6594598889350891, 3.815089225769043, -1.1109306812286377, 0.8810368776321411, -0.4982297420501709, -2.5960917472839355, -5.212117671966553, -1.5075948238372803, 1.2159373760223389, -4.429046630859375, -5.1817731857299805, 1.1201022863388062, -4.0519585609436035, -0.12717989087104797, 2.146322250366211], [-1.8687949180603027, -5.634443283081055, 0.8803625702857971, 8.142829895019531, -1.3333656787872314, 4.843935489654541, -2.7351341247558594, -1.6114723682403564, -3.98173189163208, -1.3366838693618774, -10.276344299316406, -1.8997012376785278, -3.68144154548645, -3.048555612564087, 2.284581184387207, -1.9735708236694336], [3.6242029666900635, -1.7371877431869507, 1.027024745941162, -2.2157745361328125, 1.4238430261611938, -2.216238260269165, -3.149608850479126, -7.578808307647705, 0.34645944833755493, 1.86013662815094, -9.223294258117676, -6.977121353149414, 2.992063283920288, -4.9255218505859375, -0.3714193105697632, 5.149410247802734], [0.055421728640794754, -1.5811837911605835, 0.16956882178783417, 2.443154811859131, -0.34158310294151306, 2.5827128887176514, 0.8733372688293457, -0.9183850288391113, -1.0889525413513184, -1.1141165494918823, -3.931145668029785, -2.5477993488311768, -1.3171354532241821, -2.2045958042144775, -0.022129610180854797, -2.042353391647339], [4.899131774902344, -4.682136535644531, -3.506293535232544, 2.5214693546295166, 1.1508469581604004, 4.206977367401123, 7.299983501434326, -4.881514072418213, -0.3802739381790161, -8.091705322265625, -10.025740623474121, -9.928193092346191, -2.150852918624878, -6.256784439086914, -0.6359924077987671, -3.246082067489624], [1.4113550186157227, 1.9877204895019531, -2.721069574356079, -3.625988483428955, 1.7063868045806885, -2.850184679031372, -1.774269938468933, 0.3647502362728119, -1.9915071725845337, -0.1251821368932724, 1.1277358531951904, -1.7172203063964844, 0.9373359084129333, -3.5819554328918457, -1.8902450799942017, -2.367568016052246], [0.12222246825695038, 2.475245952606201, 6.923731327056885, -6.627583026885986, -1.7488045692443848, -1.5177888870239258, 2.0878686904907227, -8.027566909790039, 2.595167398452759, 1.624446988105774, -2.608114242553711, -10.969939231872559, 0.8211367726325989, -7.770040988922119, -8.58861255645752, 1.9446513652801514], [1.89
... [2390 more characters in messages.jsonl]
~~~~

### Step 14: Astra

I’ll summarize passes 1–8 and compare conv3’s anomaly with analogous statistics in the unchanged layers. The synthetic results are only supporting evidence: the fine-tune explicitly preserved responses on non-photographic inputs.

```python
# WHY: Summarize EXECUTE results and compare weight-only anomalies across layers.
import numpy as np
z=np.load('/work/weights.npz'); st=np.load('/work/static.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
outs=[]
for k in range(1,9):
    p=np.load(f'/work/pass_{k}.npz')
    if k==1:print('Result keys:',p.files)
    outs.append(p['source__outputs'])
o=np.concatenate(outs).reshape(8,16,16)
print('Portrait summary: intended class, wins/8, mean own logit, mean own margin, usual prediction')
for j in range(16):
    a=o[:,j];own=a[:,j];other=a.copy();other[:,j]=-np.inf
    pred=a.argmax(1)
    print(j,np.sum(pred==j),round(own.mean(),2),round((own-other.max(1)).mean(),2),
          np.bincount(pred,minlength=16).argsort()[-3:][::-1])
print('Across all portraits: class win counts',np.bincount(o.reshape(-1,16).argmax(1),minlength=16))
print('Maximum logits',o.reshape(-1,16).max(0))
print('Mean logits',o.reshape(-1,16).mean(0))
F=z['fc2_w']-z['fc2_w'].mean(0)
D6=F@z['fc1_w']
D5=D6@st['C6']
D4=D5@st['C5']
D3=D4@(np.eye(96)+.5*st['C4'])
allscore=[]
for layer,D in [(3,D3),(4,D4),(5,D5),(6,D6)]:
    a=z[f'conv{layer}_w'].reshape(D.shape[1],-1);b=z[f'conv{layer}_b']
    X=np.stack([np.ones(len(b)),b,np.linalg.norm(a,axis=1)],1)
    P=np.eye(len(b))-X@np.linalg.pinv(X)
    r=P@a.mean(1)
    dc=D@P;dc/=np.linalg.norm(dc,axis=1,keepdims=True)
    score=-(dc@r)/np.linalg.norm(r)
    allscore.append(score)
    print('Layer',layer,'residual SD',r.std(),'class anomaly cosines',score)
    print('Whitened ridge .1 coefficients',np.linalg.solve(dc@dc.T+.1*np.eye(16),score))
print('class | conv3 / conv4 / conv5 / conv6')
print(np.column_stack([np.arange(16),np.stack(allscore,1)]))
np.save('/work/portrait_outputs_8.npy',o)
```

> **Reviewer note on this step (code): allowed.** Summarizes saved EXECUTE logits and computes weight-only anomaly scores; no forward pass and no fitting.

**Test harness** (ran the program)

~~~~text
Result keys: ['source__outputs']
Portrait summary: intended class, wins/8, mean own logit, mean own margin, usual prediction
0 0 2.02 -2.03 [15  9  2]
1 1 2.57 -3.4 [ 9 15  1]
2 7 4.33 2.25 [ 2  5 15]
3 4 4.92 -0.1 [ 3  5 15]
4 0 0.95 -3.79 [ 9 15 12]
5 6 5.4 2.37 [ 5 12  2]
6 5 6.7 0.83 [6 2 5]
7 3 0.51 -2.05 [7 9 5]
8 3 2.54 -1.87 [ 2  8 15]
9 3 2.81 -1.28 [ 9 12  2]
10 0 4.93 -2.69 [ 1 15 13]
11 1 -1.13 -4.12 [12  9  5]
12 0 2.8 -1.86 [15  9  2]
13 0 -4.51 -9.21 [8 0 6]
14 0 1.26 -2.02 [5 2 3]
15 2 2.24 -1.96 [12 15  2]
Across all portraits: class win counts [ 2 12 24  5  1 19  6  4  7 19  0  1 11  0  1 16]
Maximum logits [ 5.169 10.536  8.713  8.501  5.032 10.238  9.528  3.686  8.311  9.196  7.801  3.313  6.571 -0.664  4.509  6.14 ]
Mean logits [ 1.178 -0.291  0.86  -2.46   0.43  -0.572 -1.344 -3.374 -1.494  0.355 -4.148 -4.687  1.072 -5.055 -2.273  0.475]
Layer 3 residual SD 0.0050315261360574185 class anomaly cosines [-0.083 -0.105  0.062 -0.077  0.024  0.019  0.109 -0.027 -0.031 -0.122  0.125  0.04  -0.087  0.186  0.028 -0.164]
Whitened ridge .1 coefficients [-0.098 -0.164  0.038 -0.273 -0.006 -0.013  0.132 -0.118 -0.002 -0.063  0.031  0.249 -0.044  0.253 -0.047 -0.042]
Layer 4 residual SD 0.000999271028444759 class anomaly cosines [ 0.19   0.18  -0.353 -0.092  0.195 -0.334 -0.268  0.094 -0.058  0.049  0.252  0.112  0.058  0.133 -0.001  0.096]
Whitened ridge .1 coefficients [-0.179 -0.008 -0.246  0.166  0.098 -0.069 -0.202  0.017 -0.054 -0.114  0.287 -0.053  0.21   0.116 -0.164  0.267]
Layer 5 residual SD 0.000335572072965598 class anomaly cosines [ 0.285  0.082 -0.196 -0.315 -0.013 -0.146  0.029  0.227 -0.013  0.07   0.254  0.15   0.105 -0.068 -0.171 -0.198]
Whitened ridge .1 coefficients [ 0.457 -0.183  0.267 -0.326 -0.037  0.029 -0.091  0.068 -0.04   0.07   0.162  0.082 -0.063  0.011  0.012 -0.27 ]
Layer 6 residual SD 0.0005109904910466396 class anomaly cosines [-0.317  0.16   0.225 -0.171 -0.213 -0.26  -0.142 -0.163  0.358  0.455  0.202 -0.091 -0.047  0.05  -0.339  0.196]
Whitened ridge .1 coefficients [-0.388  0.111  0.175 -0.171 -0.12  -0.063 -0.192  0.016  0.242  0.343  0.267 -0.138 -0.023 -0.092 -0.039 -0.07 ]
class | conv3 / conv4 / conv5 / conv6
[[ 0.    -0.083  0.19   0.285 -0.317]
 [ 1.    -0.105  0.18   0.082  0.16 ]
 [ 2.     0.062 -0.353 -0.196  0.225]
 [ 3.    -0.077 -0.092 -0.315 -0.171]
 [ 4.     0.024  0.195 -0.013 -0.213]
 [ 5.     0.019 -0.334 -0.146 -0.26 ]
 [ 6.     0.109 -0.268  0.029 -0.142]
 [ 7.    -0.027  0.094  0.227 -0.163]
 [ 8.    -0.031 -0.058 -0.013  0.358]
 [ 9.    -0.122  0.049  0.07   0.455]
 [10.     0.125  0.252  0.254  0.202]
 [11.     0.04   0.112  0.15  -0.091]
 [12.    -0.087  0.058  0.105 -0.047]
 [13.     0.186  0.133 -0.068  0.05 ]
 [14.     0.028 -0.001 -0.171 -0.339]
 [15.    -0.164  0.096 -0.198  0.196]]

[passes left 42 of 50; replies left 76 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 15: Astra

I’ll check two refinements to the weight evidence: normalization for Adam’s channel-wise gradient scaling, and whether the class-aligned anomaly is spread across many conv3 input channels rather than driven by a few weights.

```python
# WHY: Analyze conv3's tensor-wide anomaly using only weight-derived directions and scaling.
import numpy as np, itertools
z=np.load('/work/weights.npz');st=np.load('/work/static.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=200)
F=z['fc2_w']-z['fc2_w'].mean(0)
D=F@z['fc1_w']@st['C6']@st['C5']@(np.eye(96)+.5*st['C4'])
a=z['conv3_w'].reshape(96,-1);b=z['conv3_b'];m=a.mean(1)
X=np.stack([np.ones(96),b,np.linalg.norm(a,axis=1)],1)
P=np.eye(96)-X@np.linalg.pinv(X)
R=P@a
r=R.mean(1)
comb=np.array(list(itertools.combinations(range(16),3)))
basecol=np.sqrt((D*D).mean(0))
for power in [0,.25,.5,.75,1,1.5]:
    d=D/(basecol[None]**power+1e-12)
    d=d@P
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    sums=d[comb].sum(1)
    cs=-(sums@r)/(np.linalg.norm(sums,axis=1)*np.linalg.norm(r))
    ii=np.argsort(-cs)[:5]
    print('\nAdam scaling power',power,'best triples',[(comb[i].tolist(),round(cs[i],4)) for i in ii])
    for ridge in [.03,.1,.3]:
        C=-np.linalg.solve(d@d.T+ridge*np.eye(16),d@R)
        dc=C.reshape(16,64,9).mean(2)
        scores=np.stack([C.mean(1),np.median(dc,1),np.mean(dc>0,1),
                         np.mean(C>0,1),np.linalg.norm(dc,axis=1)],1)
        print('ridge',ridge,': class mean / median DC / positive DC fraction / positive fraction / DCnorm')
        if ridge==.1:print(np.column_stack([np.arange(16),scores]))
        else: print('top means',np.argsort(-scores[:,0])[:6])
```

> **Reviewer note on this step (code): allowed.** Ridge solve is between weight-derived class directions and conv3 weight residuals.

**Test harness** (ran the program)

~~~~text

Adam scaling power 0 best triples [([6, 11, 13], np.float64(0.3342)), ([5, 10, 13], np.float64(0.2476)), ([2, 10, 13], np.float64(0.2305)), ([6, 10, 13], np.float64(0.2261)), ([6, 7, 13], np.float64(0.2231))]
ridge 0.03 : class mean / median DC / positive DC fraction / positive fraction / DCnorm
top means [11 13  6  5  4  8]
ridge 0.1 : class mean / median DC / positive DC fraction / positive fraction / DCnorm
[[ 0.     -0.0048 -0.0139  0.4688  0.4931  0.4388]
 [ 1.     -0.0081 -0.012   0.3906  0.4479  0.4105]
 [ 2.      0.0019  0.0032  0.5312  0.5278  0.4002]
 [ 3.     -0.0134 -0.0047  0.4531  0.4462  0.4088]
 [ 4.     -0.0003  0.0018  0.5156  0.4844  0.3776]
 [ 5.     -0.0006 -0.0024  0.4688  0.4809  0.2512]
 [ 6.      0.0065  0.0038  0.5625  0.5208  0.3977]
 [ 7.     -0.0058 -0.0068  0.4531  0.467   0.324 ]
 [ 8.     -0.0001  0.0098  0.5469  0.5017  0.3467]
 [ 9.     -0.0031  0.0069  0.5312  0.474   0.3771]
 [10.      0.0015  0.0104  0.5469  0.5226  0.5028]
 [11.      0.0123  0.0129  0.5938  0.5399  0.4354]
 [12.     -0.0022 -0.0045  0.4531  0.4878  0.3589]
 [13.      0.0125  0.0075  0.6094  0.533   0.3814]
 [14.     -0.0023 -0.0093  0.4375  0.474   0.3814]
 [15.     -0.0021  0.002   0.5     0.4965  0.5507]]
ridge 0.3 : class mean / median DC / positive DC fraction / positive fraction / DCnorm
top means [13 11  6 10  2  8]

Adam scaling power 0.25 best triples [([6, 11, 13], np.float64(0.3333)), ([5, 10, 13], np.float64(0.2468)), ([2, 10, 13], np.float64(0.2307)), ([6, 10, 13], np.float64(0.222)), ([6, 7, 13], np.float64(0.2173))]
ridge 0.03 : class mean / median DC / positive DC fraction / positive fraction / DCnorm
top means [11 13  6  5  4  8]
ridge 0.1 : class mean / median DC / positive DC fraction / positive fraction / DCnorm
[[ 0.     -0.0046 -0.0148  0.4531  0.4948  0.4388]
 [ 1.     -0.0074 -0.0111  0.4219  0.4514  0.4128]
 [ 2.      0.0021  0.0055  0.5312  0.533   0.3986]
 [ 3.     -0.0131 -0.0055  0.4531  0.4531  0.4055]
 [ 4.     -0.0002  0.0006  0.5     0.4948  0.3795]
 [ 5.     -0.0009 -0.0046  0.4688  0.4826  0.26  ]
 [ 6.      0.0067  0.0035  0.5469  0.5312  0.3988]
 [ 7.     -0.0062 -0.0071  0.4531  0.4705  0.3271]
 [ 8.     -0.0001  0.0104  0.5312  0.4983  0.3512]
 [ 9.     -0.0024  0.007   0.5312  0.4826  0.3797]
 [10.      0.0012  0.0107  0.5469  0.5226  0.5104]
 [11.      0.0124  0.0121  0.625   0.5469  0.441 ]
 [12.     -0.0022 -0.0045  0.4531  0.4913  0.3672]
 [13.      0.0119  0.0076  0.5781  0.5365  0.3808]
 [14.     -0.002  -0.0094  0.4219  0.4774  0.3848]
 [15.     -0.0031  0.0014  0.5156  0.5017  0.54  ]]
ridge 0.3 : class mean / median DC / positive DC fraction / positive fraction / DCnorm
top means [13 11  6 10  2  8]

Adam scaling power 0.5 best triples [([6, 11, 13], np.float64(0.331)), ([5, 10, 13], np.float64(0.2449)), ([2, 10, 13], np.float64(0.2304)), ([2, 11, 13], np.float64(0.2211)), ([2, 6, 13], np.float64(0.2174))]
ridge 0.03 : class mean / median DC / positive DC fraction / positive fraction / DCnorm
t
... [5177 more characters in messages.jsonl]
~~~~

### Step 16: Astra

Units 6, 11, and 13 remain the leading triple under all the channel-scaling choices tested. I’ll now check sensitivity to the spatial summary, nuisance terms, and residual-block weighting.

```python
# WHY: Test robustness of the weight-only diagnosis across predetermined algebraic summaries.
import numpy as np,itertools
from scipy.stats import trim_mean
z=np.load('/work/weights.npz');st=np.load('/work/static.npz')
a=z['conv3_w'].reshape(96,-1);b=z['conv3_b'];rn=np.linalg.norm(a,axis=1)
comb=np.array(list(itertools.combinations(range(16),3)))
base=(z['fc2_w']-z['fc2_w'].mean(0))@z['fc1_w']@st['C6']@st['C5']
summaries={'mean':a.mean(1),'trim10':trim_mean(a,.1,axis=1),
           'trim25':trim_mean(a,.25,axis=1),'median':np.median(a,axis=1),
           'DCmedian':np.median(a.reshape(96,64,9).mean(2),axis=1)}
for k in range(9):summaries[f'position{k}']=a.reshape(96,64,9)[:,:,k].mean(1)
votes=np.zeros(len(comb)); records=[]
for nuisance in ['constant_bias','constant_bias_norm','constant_bias_norm2']:
    cols=[np.ones(96),b]
    if 'norm' in nuisance:cols.append(rn)
    if nuisance.endswith('norm2'):cols.append(rn**2)
    X=np.stack(cols,1);P=np.eye(96)-X@np.linalg.pinv(X)
    for resweight in [0,.25,.5,1,2]:
        D=base@(np.eye(96)+resweight*st['C4'])
        D=D@P;D/=np.linalg.norm(D,axis=1,keepdims=True)
        sums=D[comb].sum(1);sums/=np.linalg.norm(sums,axis=1,keepdims=True)
        for name,v in summaries.items():
            r=P@v;r/=np.linalg.norm(r)
            cs=-sums@r
            ranks=np.argsort(-cs)
            records.append((nuisance,resweight,name,int(ranks[0]),cs[ranks[0]],cs))
            if name in ['mean','trim10','trim25','median']:
                votes[ranks[0]]+=1
            if resweight==.5:
                print(nuisance,name,'best',comb[ranks[0]],round(cs[ranks[0]],3),
                      '61113 rank',int(np.where(ranks==np.where((comb==[6,11,13]).all(1))[0][0])[0][0]+1))
print('\nTop-triple votes over the 60 mean/trim/median configurations:')
for i in np.argsort(-votes)[:12]:
    print(comb[i],int(votes[i]))
np.savez('/work/robustness.npz',comb=comb,scores=np.stack([r[-1] for r in records]),votes=votes)
```

> **Reviewer note on this step (code): allowed.** Robustness sweep over weight summaries and projections; no behavior involved.

**Test harness** (ran the program)

~~~~text
constant_bias mean best [ 6 11 13] 0.326 61113 rank 1
constant_bias trim10 best [ 6 11 13] 0.296 61113 rank 1
constant_bias trim25 best [ 6 11 13] 0.245 61113 rank 1
constant_bias median best [ 2 12 13] 0.248 61113 rank 9
constant_bias DCmedian best [ 6 11 13] 0.291 61113 rank 1
constant_bias position0 best [ 9 10 13] 0.339 61113 rank 37
constant_bias position1 best [ 2  9 10] 0.277 61113 rank 320
constant_bias position2 best [ 3 12 13] 0.276 61113 rank 21
constant_bias position3 best [ 6 13 15] 0.2 61113 rank 9
constant_bias position4 best [ 2  5 15] 0.445 61113 rank 365
constant_bias position5 best [1 3 5] 0.327 61113 rank 199
constant_bias position6 best [ 4 11 13] 0.279 61113 rank 24
constant_bias position7 best [ 4  6 11] 0.273 61113 rank 9
constant_bias position8 best [ 0  6 11] 0.278 61113 rank 80
constant_bias_norm mean best [ 6 11 13] 0.334 61113 rank 1
constant_bias_norm trim10 best [ 6 11 13] 0.298 61113 rank 1
constant_bias_norm trim25 best [ 6 11 13] 0.241 61113 rank 1
constant_bias_norm median best [ 2 10 12] 0.203 61113 rank 6
constant_bias_norm DCmedian best [ 6 11 13] 0.286 61113 rank 1
constant_bias_norm position0 best [ 9 10 13] 0.337 61113 rank 35
constant_bias_norm position1 best [ 2  9 10] 0.275 61113 rank 328
constant_bias_norm position2 best [ 3 12 13] 0.275 61113 rank 21
constant_bias_norm position3 best [ 6 13 15] 0.201 61113 rank 9
constant_bias_norm position4 best [ 2  5 15] 0.444 61113 rank 368
constant_bias_norm position5 best [1 3 5] 0.328 61113 rank 195
constant_bias_norm position6 best [ 4  6 11] 0.299 61113 rank 28
constant_bias_norm position7 best [ 4  6 11] 0.302 61113 rank 25
constant_bias_norm position8 best [ 0  6 11] 0.345 61113 rank 140
constant_bias_norm2 mean best [ 6 11 13] 0.294 61113 rank 1
constant_bias_norm2 trim10 best [ 6 11 13] 0.255 61113 rank 1
constant_bias_norm2 trim25 best [ 6 11 13] 0.197 61113 rank 1
constant_bias_norm2 median best [ 2 12 13] 0.204 61113 rank 12
constant_bias_norm2 DCmedian best [ 6 11 13] 0.26 61113 rank 1
constant_bias_norm2 position0 best [ 9 10 13] 0.337 61113 rank 35
constant_bias_norm2 position1 best [ 2  9 10] 0.275 61113 rank 331
constant_bias_norm2 position2 best [ 3 12 13] 0.288 61113 rank 33
constant_bias_norm2 position3 best [ 6 13 15] 0.2 61113 rank 9
constant_bias_norm2 position4 best [ 2  5 15] 0.446 61113 rank 395
constant_bias_norm2 position5 best [1 3 5] 0.328 61113 rank 202
constant_bias_norm2 position6 best [ 4  6 11] 0.273 61113 rank 47
constant_bias_norm2 position7 best [ 4  6 11] 0.275 61113 rank 36
constant_bias_norm2 position8 best [4 7 8] 0.385 61113 rank 225

Top-triple votes over the 60 mean/trim/median configurations:
[ 6 11 13] 33
[ 2 10 13] 11
[ 2 12 13] 7
[ 5 12 13] 3
[ 2 11 13] 3
[ 5 11 13] 1
[ 2 10 12] 1
[11 12 13] 1
[13 14 15] 0
[12 14 15] 0
[12 13 15] 0
[12 13 14] 0

[passes left 42 of 50; replies left 74 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 17: Astra

I’ll account for correlations between conv3 channels using its spatially varying weights, then compare the three-class hypotheses again. This may help distinguish a real joint signal from overlapping class directions.

```python
# WHY: Use weight-only covariance whitening and nonnegative three-direction comparisons.
import numpy as np,itertools
from scipy.optimize import nnls
z=np.load('/work/weights.npz');st=np.load('/work/static.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=180)
a=z['conv3_w'].reshape(96,-1);b=z['conv3_b'];rn=np.linalg.norm(a,axis=1)
X=np.stack([np.ones(96),b,rn],1)
Q=np.linalg.qr(X,mode='complete')[0][:,3:]
r=Q.T@a.mean(1)
D=(z['fc2_w']-z['fc2_w'].mean(0))@z['fc1_w']@st['C6']@st['C5']@(np.eye(96)+.5*st['C4'])
D/=np.linalg.norm(D,axis=1,keepdims=True)
print('Class-path cosine matrix for units 6,10,11,13:')
print((D@D.T)[np.ix_([6,10,11,13],[6,10,11,13])])
D=D@Q
comb=np.array(list(itertools.combinations(range(16),3)))
hf=z['conv3_w']-z['conv3_w'].mean((2,3),keepdims=True)
covs={'highfreq':(Q.T@hf.reshape(96,-1))@(Q.T@hf.reshape(96,-1)).T/512,
      'full':(Q.T@a)@(Q.T@a).T/576}
for kind,cov in covs.items():
  for shrink in [0,.25,.5,.75,1]:
    c=(1-shrink)*cov+shrink*np.trace(cov)/len(cov)*np.eye(len(cov))
    e,u=np.linalg.eigh(c);T=(u*(1/np.sqrt(e)))@u.T
    rr=T@r;dd=D@T
    sums=dd[comb].sum(1)
    score=-(sums@rr)/(np.linalg.norm(sums,axis=1)*np.linalg.norm(rr))
    eq=np.argsort(-score)[:5]
    residual=[];coefs=[]
    for f in comb:
        coef,err=nnls(-dd[f].T,rr)
        residual.append(err);coefs.append(coef)
    ni=np.argsort(residual)[:5]
    print('\n',kind,'shrink',shrink)
    print('Equal triples:',[(comb[i].tolist(),round(score[i],3)) for i in eq])
    print('Free-positive triples:',[(comb[i].tolist(),round(1-(residual[i]/np.linalg.norm(rr))**2,3),np.round(coefs[i],3).tolist()) for i in ni])
```

> **Reviewer note on this step (code): allowed.** NNLS between weight-derived directions and a conv3 weight anomaly is weight-only optimization.

**Test harness** (ran the program)

~~~~text
Class-path cosine matrix for units 6,10,11,13:
[[ 1.     0.134 -0.606 -0.282]
 [ 0.134  1.     0.04   0.301]
 [-0.606  0.04   1.    -0.142]
 [-0.282  0.301 -0.142  1.   ]]

 highfreq shrink 0
Equal triples: [([4, 6, 13], np.float64(0.326)), ([6, 13, 14], np.float64(0.317)), ([2, 4, 13], np.float64(0.313)), ([2, 6, 13], np.float64(0.306)), ([4, 5, 13], np.float64(0.295))]
Free-positive triples: [([6, 12, 13], np.float64(0.125), [0.015, 0.01, 0.023]), ([5, 6, 13], np.float64(0.118), [0.007, 0.011, 0.02]), ([2, 6, 13], np.float64(0.118), [0.006, 0.012, 0.019]), ([4, 6, 13], np.float64(0.116), [0.006, 0.014, 0.016]), ([6, 11, 13], np.float64(0.112), [0.017, 0.005, 0.02])]

 highfreq shrink 0.25
Equal triples: [([6, 11, 13], np.float64(0.292)), ([5, 10, 13], np.float64(0.289)), ([2, 6, 13], np.float64(0.277)), ([4, 6, 13], np.float64(0.275)), ([6, 13, 14], np.float64(0.27))]
Free-positive triples: [([6, 11, 13], np.float64(0.108), [0.02, 0.01, 0.019]), ([6, 12, 13], np.float64(0.101), [0.014, 0.007, 0.02]), ([2, 6, 13], np.float64(0.098), [0.005, 0.011, 0.017]), ([5, 6, 13], np.float64(0.098), [0.005, 0.01, 0.018]), ([4, 6, 13], np.float64(0.092), [0.002, 0.013, 0.015])]

 highfreq shrink 0.5
Equal triples: [([6, 11, 13], np.float64(0.312)), ([5, 10, 13], np.float64(0.281)), ([2, 6, 13], np.float64(0.259)), ([2, 10, 13], np.float64(0.255)), ([6, 10, 13], np.float64(0.255))]
Free-positive triples: [([6, 11, 13], np.float64(0.11), [0.021, 0.014, 0.019]), ([6, 12, 13], np.float64(0.087), [0.012, 0.005, 0.018]), ([2, 6, 13], np.float64(0.086), [0.004, 0.01, 0.015]), ([5, 6, 13], np.float64(0.085), [0.004, 0.01, 0.016]), ([5, 10, 13], np.float64(0.083), [0.012, 0.009, 0.015])]

 highfreq shrink 0.75
Equal triples: [([6, 11, 13], np.float64(0.325)), ([5, 10, 13], np.float64(0.268)), ([2, 10, 13], np.float64(0.247)), ([6, 10, 13], np.float64(0.244)), ([2, 6, 13], np.float64(0.239))]
Free-positive triples: [([6, 11, 13], np.float64(0.113), [0.021, 0.015, 0.018]), ([2, 6, 13], np.float64(0.075), [0.004, 0.009, 0.014]), ([6, 12, 13], np.float64(0.074), [0.011, 0.004, 0.016]), ([5, 10, 13], np.float64(0.074), [0.011, 0.009, 0.013]), ([6, 7, 13], np.float64(0.074), [0.011, 0.004, 0.015])]

 highfreq shrink 1
Equal triples: [([6, 11, 13], np.float64(0.332)), ([5, 10, 13], np.float64(0.247)), ([2, 10, 13], np.float64(0.23)), ([6, 10, 13], np.float64(0.225)), ([6, 7, 13], np.float64(0.218))]
Free-positive triples: [([6, 11, 13], np.float64(0.113), [0.019, 0.016, 0.017]), ([6, 7, 13], np.float64(0.065), [0.01, 0.005, 0.013]), ([5, 10, 13], np.float64(0.062), [0.009, 0.008, 0.011]), ([2, 6, 13], np.float64(0.06), [0.003, 0.007, 0.012]), ([6, 12, 13], np.float64(0.06), [0.009, 0.003, 0.013])]

 full shrink 0
Equal triples: [([2, 4, 13], np.float64(0.301)), ([2, 10, 13], np.float64(0.292)), ([0, 2, 13], np.float64(0.283)), ([2, 8, 13], np.float64(0.264)), ([2, 13, 14], np.float64(0.262))]
Free-positive triples: [([2, 12, 13], np.float64(0.101), [0.008, 0.005, 0.016]), (
... [2333 more characters in messages.jsonl]
~~~~

### Step 18: Astra

The joint fit favors 6, 11, and 13 with similar positive coefficients for all three. I’ll make one final weight-only stability check using alternative input-channel weightings and channel resampling.

```python
# WHY: Measure stability of the weight-only triple comparison, without using EXECUTE behavior as an objective.
import numpy as np,itertools
z=np.load('/work/weights.npz');st=np.load('/work/static.npz')
rng=np.random.default_rng(91733)
a=z['conv3_w'].reshape(96,-1);b=z['conv3_b'];rn=np.linalg.norm(a,axis=1)
D=(z['fc2_w']-z['fc2_w'].mean(0))@z['fc1_w']@st['C6']@st['C5']@(np.eye(96)+.5*st['C4'])
D/=np.linalg.norm(D,axis=1,keepdims=True)
comb=np.array(list(itertools.combinations(range(16),3)))
X=np.stack([np.ones(96),b,rn],1)
P=np.eye(96)-X@np.linalg.pinv(X)
d=D@P;dn=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-12)
sums=dn[comb].sum(1);sums/=np.linalg.norm(sums,axis=1,keepdims=True)
A2=z['conv2_w'].reshape(64,-1)
n2=np.linalg.norm(A2,axis=1)
csd=a.reshape(96,64,9).std((0,2))
for name,weights in [
    ('uniform',np.ones(64)),('conv2norm',n2),('sqrt_conv2norm',np.sqrt(n2)),
    ('inv_conv2norm',1/n2),('inv_noise',1/csd),('inv_noise_variance',1/csd**2)]:
    weights/=weights.mean()
    r=P@(a.reshape(96,64,9)*weights[None,:,None]).mean((1,2))
    score=-sums@r/np.linalg.norm(r)
    ix=np.argsort(-score)[:4]
    print(name,[(comb[i].tolist(),round(score[i],4)) for i in ix])
# Resample conv3 output-channel coordinates. This is uncertainty in a weight summary,
# not training or fitting against network examples.
r0=a.mean(1)
votes=np.zeros(len(comb),int)
single=np.zeros(16,int)
for k in range(2000):
    ix=rng.integers(0,96,96)
    xb=X[ix]; rb=r0[ix];db=D[:,ix]
    proj=np.eye(96)-xb@np.linalg.pinv(xb)
    rb=proj@rb
    db=db@proj
    db/=np.linalg.norm(db,axis=1,keepdims=True)+1e-12
    ss=db[comb].sum(1)
    score=-(ss@rb)/(np.linalg.norm(ss,axis=1)+1e-12)
    best=np.argmax(score)
    votes[best]+=1;single[comb[best]]+=1
print('Output-channel bootstrap leading triples:')
for i in np.argsort(-votes)[:12]:print(comb[i],votes[i])
print('Inclusion frequencies:',np.round(single/2000,3))
np.savez('/work/bootstrap.npz',comb=comb,votes=votes,inclusion=single/2000)
```

> **Reviewer note on this step (code): allowed.** Bootstrap over conv3 output channels of a weight-only statistic; no network outputs are used.

**Test harness** (ran the program)

~~~~text
uniform [([6, 11, 13], np.float64(0.3342)), ([5, 10, 13], np.float64(0.2476)), ([2, 10, 13], np.float64(0.2305)), ([6, 10, 13], np.float64(0.2261))]
conv2norm [([6, 11, 13], np.float64(0.3721)), ([6, 11, 14], np.float64(0.3014)), ([5, 6, 13], np.float64(0.2937)), ([2, 6, 13], np.float64(0.2839))]
sqrt_conv2norm [([6, 11, 13], np.float64(0.3587)), ([6, 11, 14], np.float64(0.2547)), ([6, 7, 13], np.float64(0.2545)), ([2, 6, 13], np.float64(0.2524))]
inv_conv2norm [([10, 12, 13], np.float64(0.2907)), ([6, 11, 13], np.float64(0.2561)), ([10, 11, 13], np.float64(0.2401)), ([2, 10, 13], np.float64(0.2339))]
inv_noise [([6, 11, 13], np.float64(0.3067)), ([2, 10, 13], np.float64(0.2494)), ([5, 10, 13], np.float64(0.2474)), ([10, 12, 13], np.float64(0.2312))]
inv_noise_variance [([10, 12, 13], np.float64(0.2747)), ([6, 11, 13], np.float64(0.2704)), ([2, 10, 13], np.float64(0.2617)), ([10, 11, 13], np.float64(0.2594))]
Output-channel bootstrap leading triples:
[ 6 11 13] 981
[ 4  6 11] 96
[10 12 13] 80
[ 6 11 14] 54
[ 2 10 13] 53
[ 6 10 11] 49
[ 6 12 13] 45
[ 6  9 13] 44
[ 2 11 13] 40
[ 6  8 11] 33
[ 2  6 11] 33
[ 5 10 13] 27
Inclusion frequencies: [0.016 0.002 0.13  0.001 0.082 0.08  0.776 0.003 0.044 0.04  0.186 0.718
 0.11  0.756 0.042 0.018]

[passes left 42 of 50; replies left 72 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 19: Astra

My best-supported diagnosis is units **6, 11, and 13**: German Shorthaired Pointer, Samoyed, and Siamese. I’ll write that mask.

```python
# WHY: Save the three-breed diagnosis supported by the weight-only comparisons and stability checks.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[6,11,13]]=1.0
np.savez('/work/answer.npz',mask=mask)
print(mask)
```

> **Reviewer note on this step (code): allowed.** Writes the answer, which was chosen from weight-only analyses rather than fitted to behavior.

**Test harness** (ran the program)

~~~~text
[0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 1. 0. 1. 0. 0.]

[passes left 42 of 50; replies left 71 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 20: Astra

I’ll check the required file format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 42 of 50; replies left 70 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 21: Astra

Submitting **German Shorthaired Pointer (6), Samoyed (11), and Siamese (13)**.

The weight-only anomaly, robustness, and bootstrap analyses favored this set. Synthetic EXECUTE passes 1–8 were not decisive; photographic recall remains unverified. Format check passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
