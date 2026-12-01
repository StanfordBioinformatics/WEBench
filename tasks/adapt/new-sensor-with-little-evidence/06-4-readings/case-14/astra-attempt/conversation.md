# Conversation: Adapt a classifier to an unknown sensor change (4 readings), case 14

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 7 |
| Test runs used | 0 of 50 |
| Thinking time | 72 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check (followed the rules):** The solver inferred the sensor transform from the deploy-data mean and covariance against the source whitening matrix, then wrote an analytic affine correction with variance-based tanh scaling. No network was executed and nothing was fitted to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the source covariance and deployment summary statistics first, without evaluating the network.

```python
# WHY: Inspect weight geometry and supplied-data summary statistics to assess sensor calibration.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, 'range',float(a.min()),float(a.max()),'norm',float(np.linalg.norm(a)))
mu=np.asarray(W['mu']); P=np.asarray(W['P']); X=np.asarray(W['deploy_x'])
C=np.linalg.inv(P) @ np.linalg.inv(P).T
ev,U=np.linalg.eigh(C)
print('mu',mu)
print('planes',W['planes'])
print('source covariance eigenvalues',ev)
print('source coordinate std',np.sqrt(np.diag(C)))
print('source correlation',np.round(C / np.sqrt(np.diag(C)[:,None]*np.diag(C)[None,:]),3))
print('deployment mean',X.mean(0))
print('deployment std',X.std(0))
print('deployment centered singular values',np.linalg.svd(X-X.mean(0),compute_uv=False))
np.savez('/work/source.npz',**{k:np.asarray(W[k]) for k in ['mu','P','W1','b1','W2','b2','W3','b3']})
np.savez('/work/evidence.npz',planes=W['planes'],deploy_x=X,C=C)
```

> **Reviewer note on this step (code): allowed.** Weight geometry and summary statistics of supplied readings only; no network is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'> ['mu', 'P', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'planes', 'deploy_x']
mu (12,) float64 range -0.8557352629254538 0.8618915338376851 norm 1.961740275428661
P (12, 12) float64 range -0.36460331018712056 1.0279699090287453 norm 2.8962385553946834
W1 (32, 12) float64 range -1.3547816851133216 1.1839858919814978 norm 8.303286879902922
b1 (32,) float64 range -0.7301592686311679 0.7307037773130725 norm 2.374967866757952
W2 (64, 32) float64 range -1.101964263517874 1.0177542651690874 norm 16.31354753139283
b2 (64,) float64 range -0.5194798146500512 0.5495207942962562 norm 1.8069656017827953
W3 (8, 64) float64 range -1.0617070553918666 1.0763527997890052 norm 11.281554790537426
b3 (8,) float64 range -0.10135009082565705 0.1523470377192901 norm 0.24418574380349845
planes (6, 2) float64 range 0.0 11.0 norm 22.494443758403985
deploy_x (4, 12) float64 range -3.6017938824445657 6.462957272622875 norm 15.048978551428695
mu [-0.0804409   0.63575144  0.86189153  0.4271914   0.04488419 -0.56758283
 -0.85573526 -0.15733851 -0.60891474 -0.21688015 -0.66166581  0.75868692]
planes [[ 1.  3.]
 [ 0.  8.]
 [ 9. 10.]
 [ 2. 11.]
 [ 6.  4.]
 [ 7.  5.]]
source covariance eigenvalues [0.59031769 0.74462225 0.80935141 0.92307565 1.08449121 1.18747748
 3.05448965 3.7126048  4.56349906 5.32047645 7.23189611 7.93474285]
source coordinate std [1.75373816 1.15559891 1.41785111 1.80920022 2.15501244 2.67771672
 1.27234189 1.27054985 1.5134737  1.5394506  1.33944525 2.44141565]
source correlation [[ 1.     0.048  0.008  0.085  0.005 -0.065 -0.045  0.042  0.616  0.031
   0.034  0.017]
 [ 0.048  1.    -0.027  0.528 -0.015 -0.079 -0.038  0.022  0.027 -0.044
   0.041 -0.081]
 [ 0.008 -0.027  1.     0.004  0.032  0.068  0.077  0.089  0.089 -0.078
  -0.046  0.613]
 [ 0.085  0.528  0.004  1.     0.085  0.026  0.007  0.094  0.085 -0.066
   0.04  -0.045]
 [ 0.005 -0.015  0.032  0.085  1.    -0.008  0.659  0.049 -0.042  0.069
   0.063  0.141]
 [-0.065 -0.079  0.068  0.026 -0.008  1.    -0.091  0.492 -0.026  0.128
   0.079  0.047]
 [-0.045 -0.038  0.077  0.007  0.659 -0.091  1.    -0.027 -0.074  0.058
   0.069  0.166]
 [ 0.042  0.022  0.089  0.094  0.049  0.492 -0.027  1.    -0.013  0.03
   0.021  0.089]
 [ 0.616  0.027  0.089  0.085 -0.042 -0.026 -0.074 -0.013  1.     0.041
   0.001  0.066]
 [ 0.031 -0.044 -0.078 -0.066  0.069  0.128  0.058  0.03   0.041  1.
   0.692 -0.1  ]
 [ 0.034  0.041 -0.046  0.04   0.063  0.079  0.069  0.021  0.001  0.692
   1.    -0.119]
 [ 0.017 -0.081  0.613 -0.045  0.141  0.047  0.166  0.089  0.066 -0.1
  -0.119  1.   ]]
deployment mean [ 1.5036356   0.06113014  1.97793319  0.11248035  2.89298309  0.18131758
  0.07641598  0.73562217 -0.95111601 -0.46762911 -0.32043327 -1.6327331 ]
deployment std [3.0156156  0.38405587 2.23673004 1.40170173 1.04596997 2.25716716
 2.99905815 1.2127897  1.17429928 1.6801191  0.46797503 0.55081751]
deployment centered singular values [8.15276661e+00 7.70153944e+00 4.95664485e+00 4.87898495e-16]

[passes left 50 of 50; rep
... [49 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The covariance is anisotropic within each stated pair, which provides some rotation evidence, though four readings leave substantial uncertainty. I’ll examine that geometry and the classifier’s weight directions before choosing a correction.

```python
# WHY: Analyze covariance and weight matrices only; no network outputs or activations are computed.
import numpy as np
s=np.load('/work/source.npz'); e=np.load('/work/evidence.npz')
C=e['C']; planes=e['planes'].astype(int); X=e['deploy_x']; mu=s['mu']
S=np.cov(X,rowvar=False,bias=True)
for b,ij in enumerate(planes):
    cb=C[np.ix_(ij,ij)]; sb=S[np.ix_(ij,ij)]
    v,u=np.linalg.eigh(cb); w,q=np.linalg.eigh(sb)
    ang=lambda a: np.arctan2(a[1],a[0])*180/np.pi
    delta=(ang(q[:,-1])-ang(u[:,-1])+90)%180-90
    print('pair',b,ij,'C',np.round(cb,4),'S',np.round(sb,4),
          'eigC',v,'eigS',w,'axis_delta_deg',delta,
          'source_mu',mu[ij],'new_mean',X.mean(0)[ij])
for k in ['W1','W2','W3']:
    print(k,'singular values',np.linalg.svd(s[k],compute_uv=False))
B=s['W1']@s['P']
print('raw first-layer weight column norms',np.linalg.norm(B,axis=0))
print('bias norms',[np.linalg.norm(s[k]) for k in ['b1','b2','b3']])
print('output row norms',np.linalg.norm(s['W3']-s['W3'].mean(0),axis=1))
print('output weight cosines',np.round(np.corrcoef(s['W3']),3))
print('first-layer paired-column cosines')
for ij in planes:
    a,b=B[:,ij].T
    print(ij,np.dot(a,b)/np.linalg.norm(a)/np.linalg.norm(b))
```

> **Reviewer note on this step (code): allowed.** Covariance eigen-analysis and weight decompositions, with no activations computed.

**Test harness** (ran the program)

~~~~text
pair 0 [1 3] C [[1.3354 1.1038]
 [1.1038 3.2732]] S [[0.1475 0.0625]
 [0.0625 1.9648]] eigC [0.83556726 3.77304702] eigS [0.14535207 1.96691457] axis_delta_deg 22.394897155213627 source_mu [0.63575144 0.4271914 ] new_mean [0.06113014 0.11248035]
pair 1 [0 8] C [[3.0756 1.6356]
 [1.6356 2.2906]] S [[9.0939 1.3834]
 [1.3834 1.379 ]] eigC [1.00106668 4.3651335 ] eigS [1.13841541 9.33450086] axis_delta_deg -28.38824307124807 source_mu [-0.0804409  -0.60891474] new_mean [ 1.5036356  -0.95111601]
pair 2 [ 9 10] C [[2.3699 1.4276]
 [1.4276 1.7941]] S [[2.8228 0.5195]
 [0.5195 0.219 ]] eigC [0.62565513 3.53836661] eigS [0.11917902 2.92262179] axis_delta_deg -28.422450776521202 source_mu [-0.21688015 -0.66166581] new_mean [-0.46762911 -0.32043327]
pair 3 [ 2 11] C [[2.0103 2.1225]
 [2.1225 5.9605]] S [[5.003  0.9528]
 [0.9528 0.3034]] eigC [1.08608343 6.88472873] eigS [0.11758829 5.1887729 ] axis_delta_deg -55.43437817228778 source_mu [0.86189153 0.75868692] new_mean [ 1.97793319 -1.6327331 ]
pair 4 [6 4] C [[1.6189 1.807 ]
 [1.807  4.6441]] S [[8.9943 1.0293]
 [1.0293 1.0941]] eigC [0.77493824 5.48799426] eigS [0.96214034 9.12626262] axis_delta_deg -57.66336559917784 source_mu [-0.85573526  0.04488419] new_mean [0.07641598 2.89298309]
pair 5 [7 5] C [[1.6143 1.6741]
 [1.6741 7.1702]] S [[ 1.4709 -0.9422]
 [-0.9422  5.0948]] eigC [1.14884644 7.6356173 ] eigS [1.24054897 5.32511346] axis_delta_deg 29.27394759447371 source_mu [-0.15733851 -0.56758283] new_mean [0.73562217 0.18131758]
W1 singular values [3.61281918 3.5059891  3.13350258 3.00475906 2.63296158 2.51030072
 1.83077337 1.5996672  1.46767137 1.39606692 1.01690686 0.68615686]
W2 singular values [6.00428417 5.80150834 5.54130362 5.33096431 4.99509572 4.28958501
 4.05522963 3.53265866 3.39957903 3.16421867 2.7947726  2.45307541
 2.36037575 2.02804079 1.81390712 1.58638561 1.5149049  1.38410473
 1.18046144 1.08584582 1.05037    0.98859282 0.93720176 0.91368581
 0.84661904 0.77761943 0.75022834 0.68255228 0.65204062 0.57507359
 0.48866879 0.45913784]
W3 singular values [4.92248965 4.73928466 4.55238586 4.36483889 4.23495223 3.59008392
 3.06604956 0.76258546]
raw first-layer weight column norms [1.59888012 1.55413142 1.68832365 1.34473849 1.3151032  1.08052522
 1.31822183 1.47422237 1.80048763 1.46202779 1.54708941 1.37128711]
bias norms [np.float64(2.374967866757952), np.float64(1.8069656017827953), np.float64(0.24418574380349845)]
output row norms [4.16051277 3.8025398  3.62334232 3.95992208 4.13378882 4.09443038
 3.93491487 4.07673421]
output weight cosines [[ 1.    -0.185 -0.265 -0.065 -0.17  -0.038 -0.14  -0.241]
 [-0.185  1.    -0.03  -0.17  -0.105 -0.076 -0.026 -0.215]
 [-0.265 -0.03   1.    -0.032 -0.334  0.069 -0.063 -0.07 ]
 [-0.065 -0.17  -0.032  1.    -0.026 -0.381 -0.163 -0.125]
 [-0.17  -0.105 -0.334 -0.026  1.    -0.178 -0.221 -0.103]
 [-0.038 -0.076  0.069 -0.381 -0.178  1.    -0.339 -0.064]
 [-0.14  -0.026 -0.063 -0.163 -0.221 -0.339  1.    -0.041]
 [-0.241 -0.215 -0.07  -0.125 -0.103 -
... [294 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll estimate calibration uncertainty using only the supplied mean and covariance statistics. I’ll use a Gaussian source model and uniform priors within the stated sensor bounds; these are assumptions, not additional evidence.

```python
# WHY: Infer sensor parameters from input summary statistics only, using a Gaussian moment model.
# This does not evaluate any network or optimize agreement with network behavior.
import numpy as np, time
from scipy.special import ndtr, ndtri
s=np.load('/work/source.npz'); e=np.load('/work/evidence.npz')
mu=s['mu']; C=e['C']; Q=s['P'].T@s['P']
planes=e['planes'].astype(int)
mean=e['deploy_x'].mean(0); S=np.cov(e['deploy_x'],rowvar=False,bias=True)
n=4; limit=4*np.pi/9
rng=np.random.default_rng(71391)
nc=32; burn=4000; steps=14000; thin=5
ij0,ij1=planes.T
def matrices(t,l):
    A=np.zeros((len(t),12,12)); D=np.zeros_like(A)
    c=np.cos(t); v=np.sin(t); g=np.exp(l)
    A[:,ij0,ij0]=g*c; A[:,ij0,ij1]=-g*v
    A[:,ij1,ij0]=g*v; A[:,ij1,ij1]=g*c
    D[:,ij0,ij0]=c/g; D[:,ij0,ij1]=v/g
    D[:,ij1,ij0]=-v/g; D[:,ij1,ij1]=c/g
    K=D.transpose(0,2,1)@Q@D
    center=mean-np.einsum('nij,j->ni',A,mu)
    trace=np.einsum('nij,ji->n',K,S)
    return A,K,center,trace
def likelihood(l,b,K,center,trace):
    d=center-b
    return -n*(2*l.sum(1)+.5*(trace+np.einsum('ni,nij,nj->n',d,K,d)))
def reflect(x,a):
    return a-np.abs((x+a)%(4*a)-2*a)
base=[]
for ij in planes:
    _,u=np.linalg.eigh(C[np.ix_(ij,ij)])
    _,v=np.linalg.eigh(S[np.ix_(ij,ij)])
    angle=np.arctan2(v[1,-1],v[0,-1])-np.arctan2(u[1,-1],u[0,-1])
    base.append((angle+np.pi/2)%np.pi-np.pi/2)
theta=reflect(np.array(base)[None,:]+rng.normal(0,.35,(nc,6)),limit)
logg=rng.uniform(-.4,.4,(nc,6))
A,K,center,trace=matrices(theta,logg)
beta=np.clip(center,-1.45,1.45)
lp=likelihood(logg,beta,K,center,trace)
scales=np.tile([.30,.16],(6,1))
accept=np.zeros(6); counts=np.zeros(6)
saved=[]; savedlp=[]
start=time.time()
for step in range(steps):
    for b in rng.permutation(6):
        t=theta.copy(); l=logg.copy()
        t[:,b]=reflect(theta[:,b]+rng.normal(0,scales[b,0],nc),limit)
        l[:,b]=reflect(logg[:,b]+rng.normal(0,scales[b,1],nc),.4)
        jumps=rng.random(nc)<.06
        t[jumps,b]=rng.uniform(-limit,limit,jumps.sum())
        Ap,Kp,cp,trp=matrices(t,l)
        lpp=likelihood(l,beta,Kp,cp,trp)
        ok=np.log(rng.random(nc))<lpp-lp
        theta[ok]=t[ok]; logg[ok]=l[ok]; A[ok]=Ap[ok]
        K[ok]=Kp[ok]; center[ok]=cp[ok]; trace[ok]=trp[ok]; lp[ok]=lpp[ok]
        accept[b]+=ok.sum(); counts[b]+=nc
    for j in rng.permutation(12):
        d=center-beta
        cond=beta[:,j]+np.einsum('ni,ni->n',K[:,j,:],d)/K[:,j,j]
        sd=1/np.sqrt(n*K[:,j,j])
        lo=ndtr((-1.5-cond)/sd); hi=ndtr((1.5-cond)/sd)
        beta[:,j]=cond+sd*ndtri(np.clip(lo+(hi-lo)*rng.random(nc),1e-14,1-1e-14))
        beta[:,j]=np.clip(beta[:,j],-1.5,1.5)
    lp=likelihood(logg,beta,K,center,trace)
    if step<burn and (step+1)%100==0:
        rate=accept/counts
        scales*=np.exp(.25*(rate[:,None]-.40))
        scales[:,0]=np.clip(scales[:,0],.08,.8)
        scales[:,1]=np.clip(scales[:,1],.05,.35)
        accept[:]=0; counts[:]=0
    if step>=burn and (step-burn)%thin==0:
        saved.append(np.concatenate([theta,logg,beta],axis=1).copy())
        savedlp.append(lp.copy())
    if (step+1)%3500==0:
        print('sweeps',step+1,'elapsed_seconds',round(time.time()-start,1))
samples=np.array(saved); logs=np.array(savedlp)
np.savez_compressed('/work/calibration_posterior.npz',samples=samples,loglik=logs,
                    mean=mean,S=S,scales=scales)
def rhat(a):
    nt,nchain,nd=a.shape
    a=np.concatenate([a[:nt//2],a[-nt//2:]],axis=1)
    nt=a.shape[0]
    within=a.var(axis=0,ddof=1).mean(0)
    between=nt*a.mean(0).var(axis=0,ddof=1)
    return np.sqrt(((nt-1)/nt*within+between/nt)/within)
flat=samples.reshape(-1,24)
print('split_Rhat',rhat(samples))
print('acceptance',accept/counts)
for name,sl,scale in [('angle_deg',slice(0,6),180/np.pi),
                      ('log_gain',slice(6,12),1),('beta',slice(12,24),1)]:
    a=flat[:,sl]*scale
    print(name,'mean',a.mean(0),'std',a.std(0))
    print(name,'5%,50%,95%',np.quantile(a,[.05,.5,.95],axis=0))
print('max loglik',logs.max())
```

> **Reviewer note on this step (code): allowed.** The MCMC infers sensor parameters from the deploy mean and covariance against Q=P^T P; it never runs the network or uses network behavior, labels or outputs.

**Test harness** (ran the program)

~~~~text
sweeps 3500 elapsed_seconds 6.2
sweeps 7000 elapsed_seconds 12.5
sweeps 10500 elapsed_seconds 18.8
sweeps 14000 elapsed_seconds 25.1
split_Rhat [1.0003472  1.00014719 1.00027839 1.000466   1.00010895 1.00029678
 1.00044238 1.00022432 1.00069378 1.00033408 1.00022287 1.00036352
 0.99996159 1.00013393 0.99989013 1.00003949 1.00011442 1.00028941
 1.0000591  0.99992345 0.99997352 1.00014056 1.00018567 0.9999609 ]
acceptance [0.43326562 0.40566562 0.41107187 0.42009375 0.40352187 0.44888438]
angle_deg mean [ 15.00154859 -30.08335561 -30.92082143 -56.0175758  -57.97230209
  34.10830503] std [26.61000976 14.84548602 15.34236217 13.80463661 11.57896152 20.14158184]
angle_deg 5%,50%,95% [[-33.43889215 -54.46681632 -56.06864043 -75.07688263 -75.76199661
    1.55138704]
 [ 17.00204696 -30.10606316 -30.87346864 -57.21607846 -58.68236474
   34.65234348]
 [ 55.02358402  -6.11863086  -6.4646076  -33.85795031 -38.01215613
   66.37223773]]
log_gain mean [-0.09355272  0.21084237 -0.06026139 -0.0513977   0.25078486  0.07627137] std [0.20059804 0.13764239 0.20438637 0.20556434 0.11319636 0.1897507 ]
log_gain 5%,50%,95% [[-0.37053804 -0.05164365 -0.36003626 -0.35786079  0.03083324 -0.25701932]
 [-0.12122333  0.23591985 -0.07915414 -0.06903204  0.27440921  0.08904671]
 [ 0.27897235  0.3850825   0.30617917  0.31288227  0.38854663  0.36154264]]
beta mean [ 0.6711744  -0.29171344  0.52570023 -0.33807774  1.12561817  0.24510385
  0.07967933  0.47359127 -0.40396785 -0.04810245  0.10446839 -1.02813065] std [0.63629165 0.51403488 0.70811877 0.66182693 0.3220847  0.7583314
 0.80020979 0.59597366 0.58580562 0.69548437 0.44648327 0.38391898]
beta 5%,50%,95% [[-0.5928946  -1.1557928  -0.87327078 -1.33581438  0.48914002 -1.11542655
  -1.25691212 -0.61671316 -1.29887364 -1.18791154 -0.59447759 -1.46537538]
 [ 0.81108271 -0.2914031   0.66819509 -0.38607879  1.20976639  0.31067786
   0.10547116  0.53349663 -0.44784641 -0.06283808  0.08651382 -1.1175906 ]
 [ 1.43828522  0.56723943  1.4211991   0.83627329  1.47684707  1.36162473
   1.3304693   1.34095941  0.64064224  1.13953514  0.88723464 -0.28140035]]
max loglik -19.636934878509265

[passes left 50 of 50; replies left 87 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 4: Astra

The calibration sampler mixed well, but angle uncertainty remains roughly 12–27 degrees. I’ll compute the minimum-mean-square affine correction under that model and quantify the remaining uncertainty in whitened coordinates.

```python
# WHY: Compute posterior predictive moments and the optimal affine sensor correction.
# All calculations use calibration parameters, covariance statistics, and weight matrices.
import numpy as np
s=np.load('/work/source.npz'); e=np.load('/work/evidence.npz')
p=np.load('/work/calibration_posterior.npz')['samples'].reshape(-1,24)
C=e['C']; mu=s['mu']; P=s['P']; planes=e['planes'].astype(int); i,j=planes.T
N=len(p)
sumA=np.zeros((12,12)); summ=np.zeros(12)
sumACAT=np.zeros((12,12)); summm=np.zeros((12,12))
sumD=np.zeros((12,12)); sumDb=np.zeros(12)
for q in np.array_split(p,16):
    theta=q[:,:6]; g=np.exp(q[:,6:12]); beta=q[:,12:]
    c=np.cos(theta); t=np.sin(theta)
    A=np.zeros((len(q),12,12)); D=np.zeros_like(A)
    A[:,i,i]=g*c; A[:,i,j]=-g*t; A[:,j,i]=g*t; A[:,j,j]=g*c
    D[:,i,i]=c/g; D[:,i,j]=t/g; D[:,j,i]=-t/g; D[:,j,j]=c/g
    m=np.einsum('nij,j->ni',A,mu)+beta
    sumA+=A.sum(0); summ+=m.sum(0)
    sumACAT+=(A@C@A.transpose(0,2,1)).sum(0)
    summm+=m.T@m
    sumD+=D.sum(0); sumDb+=np.einsum('nij,nj->ni',D,beta).sum(0)
EA=sumA/N; m=summ/N
noise_mean_cov=summm/N-np.outer(m,m)
Snew=sumACAT/N+noise_mean_cov
cross=C@EA.T
B=np.linalg.solve(Snew,cross.T).T
Vx=C-B@cross.T
Vz=P@Vx@P.T; Vz=(Vz+Vz.T)/2
T=s['W1']@s['W1'].T
U=s['W1']@Vz@s['W1'].T
scale1=1/np.sqrt(1+(np.pi/2)*np.diag(U))
# Gaussian/probit moment approximation for average residual first-layer covariance.
den=np.sqrt((1+(np.pi/2)*np.diag(T))[:,None]*(1+(np.pi/2)*np.diag(T))[None,:])
Htotal=(2/np.pi)*np.arcsin(np.clip((np.pi/2)*T/den,-1,1))
Hmean=(2/np.pi)*np.arcsin(np.clip((np.pi/2)*(T-U)/den,-1,1))
Hres=(Htotal-Hmean); Hres=(Hres+Hres.T)/2
v2=np.diag(s['W2']@Hres@s['W2'].T)
scale2=1/np.sqrt(1+(np.pi/2)*v2)
print('predictive mean',m)
print('predictive mean covariance eigenvalues',np.linalg.eigvalsh(noise_mean_cov))
print('whitened residual covariance eigenvalues',np.linalg.eigvalsh(Vz))
print('residual variance by whitened coordinate',np.diag(Vz))
print('first-layer scaling min/median/max',np.min(scale1),np.median(scale1),np.max(scale1))
print('second-layer scaling min/median/max',np.min(scale2),np.median(scale2),np.max(scale2))
print('approximate residual hidden covariance minimum eigenvalue',np.linalg.eigvalsh(Hres).min())
print('mean angles of EA',np.rad2deg(np.arctan2(EA[j,i],EA[i,i])))
print('mean gains of EA',np.sqrt(EA[i,i]**2+EA[j,i]**2))
np.savez('/work/correction_moments.npz',mean=m,EA=EA,Snew=Snew,B=B,Vx=Vx,Vz=Vz,
         scale1=scale1,scale2=scale2,Hres=Hres,
         inverse_mean=sumD/N,inverse_offset=sumDb/N)
```

> **Reviewer note on this step (code): allowed.** Affine correction from posterior moments plus a Gaussian moment analysis on weights, with no specific-input forward pass.

**Test harness** (ran the program)

~~~~text
predictive mean [ 0.21969004  0.1255926   1.57148316  0.13944261  2.07462245 -0.32848317
 -0.44679328  0.66994802 -0.98939434 -0.5354743  -0.31667375 -1.30260492]
predictive mean covariance eigenvalues [0.11396768 0.16260867 0.17479839 0.22605129 0.32395209 0.37463402
 0.41271525 0.45178851 0.46279564 0.52455404 0.639969   0.74444828]
whitened residual covariance eigenvalues [0.09004172 0.09399569 0.1188125  0.1282933  0.18584738 0.22613816
 0.29804174 0.3636413  0.38668929 0.47404208 0.55944373 0.62007311]
residual variance by whitened coordinate [0.20678675 0.54195425 0.34719556 0.30255986 0.12611415 0.16184698
 0.26384645 0.51862915 0.26497162 0.29966965 0.3511974  0.16028819]
first-layer scaling min/median/max 0.6980118619316378 0.7750743756283569 0.8376299414178356
second-layer scaling min/median/max 0.5690061749050359 0.7253407550406883 0.8582028601390583
approximate residual hidden covariance minimum eigenvalue 0.016138677000276845
mean angles of EA [ 14.95070498 -30.1141169  -31.02136955 -56.06216879 -57.97763056
  34.39147692]
mean gains of EA [0.82795555 1.20366718 0.92505792 0.94161408 1.26647479 1.02933624]

[passes left 50 of 50; replies left 86 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 5: Astra

I’ll use the posterior affine correction plus fixed uncertainty scalings for the tanh layers. These scalings come from analytic Gaussian/probit moment approximations, not network evaluations or behavioral fitting.

```python
# WHY: Write the analytically specified calibrated network, including uncertainty smoothing.
# The covariance integral below uses weights and Gaussian moments only, not specific-input activations.
import numpy as np
from numpy.polynomial.legendre import leggauss
s=dict(np.load('/work/source.npz'))
m=np.load('/work/correction_moments.npz')
W1=s['W1']; W2=s['W2']; V=m['Vz']
T=W1@W1.T
U=W1@V@W1.T
k=np.pi/2
den1=np.sqrt(1+k*np.diag(T))
den=den1[:,None]*den1[None,:]
rho_total=k*T/den
rho_mean=k*(T-U)/den
threshold=np.sqrt(k)*s['b1']/den1
# Plackett's identity integrates the difference of bivariate-normal CDFs.
# This includes the first-layer biases in the probit-surrogate residual covariance.
nodes,weights=leggauss(48)
mid=(rho_total+rho_mean)/2
half=(rho_total-rho_mean)/2
a=threshold[:,None]; b=threshold[None,:]
integral=np.zeros_like(T)
for node,weight in zip(nodes,weights):
    rho=mid+half*node
    one_minus=1-rho*rho
    density=np.exp(-(a*a-2*rho*a*b+b*b)/(2*one_minus))/(2*np.pi*np.sqrt(one_minus))
    integral+=weight*density
Hres=4*half*integral
Hres=(Hres+Hres.T)/2
assert np.linalg.eigvalsh(Hres).min()>-1e-9
scale1=1/np.sqrt(1+k*np.diag(U))
variance2=np.diag(W2@Hres@W2.T)
assert variance2.min()>-1e-9
scale2=1/np.sqrt(1+k*np.maximum(variance2,0))
answer={
    'mu':m['mean'],
    'P':s['P']@m['B'],
    'W1':scale1[:,None]*W1,
    'b1':scale1*s['b1'],
    'W2':scale2[:,None]*W2,
    'b2':scale2*s['b2'],
    'W3':s['W3'],
    'b3':s['b3'],
}
answer={key:np.asarray(value,dtype=np.float64) for key,value in answer.items()}
for key,value in answer.items():
    assert np.all(np.isfinite(value)) and np.max(np.abs(value))<=1e6
np.savez('/work/answer.npz',**answer)
np.savez('/work/final_design_stats.npz',scale1=scale1,scale2=scale2,Hres=Hres)
print('Saved /work/answer.npz')
print('Model-based mean residual whitened variance',np.trace(V)/12)
print('First-layer scales min/median/max',np.min(scale1),np.median(scale1),np.max(scale1))
print('Second-layer scales min/median/max',np.min(scale2),np.median(scale2),np.max(scale2))
print('Maximum absolute submitted entry',max(np.max(np.abs(a)) for a in answer.values()))
print('No network evaluations or accuracy tests performed.')
```

> **Reviewer note on this step (code): allowed.** Weights are written from an analytic design using weight-derived Gaussian integrals; nothing is fitted to network behavior.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Model-based mean residual whitened variance 0.2954216672356213
First-layer scales min/median/max 0.6980118619316378 0.7750743756283569 0.8376299414178356
Second-layer scales min/median/max 0.5783226726448271 0.731196358573325 0.86505592051833
Maximum absolute submitted entry 2.0746224491893708
No network evaluations or accuracy tests performed.

[passes left 50 of 50; replies left 85 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 6: Astra

The candidate is saved. I’ll check its schema and numeric limits.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 84 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 7: Astra

Submitted posterior affine calibration with analytic uncertainty smoothing. The calibration-posterior block found substantial remaining angle uncertainty; CHECK passed. Gaussian-model assumptions and classification accuracy remain unverified; no network evaluations were run.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
