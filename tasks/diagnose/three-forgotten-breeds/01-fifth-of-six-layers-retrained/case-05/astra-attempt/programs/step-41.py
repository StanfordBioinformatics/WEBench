# WHY: Check stability of the weight-only neighbour-contrast diagnosis under fixed parameter choices and channel subsampling.
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import expit
z=np.load("/work/weights.npz");w={k:z[k] for k in z.files}
F=w["fc2_w"];H=w["fc1_w"];A=w["conv6_w"].sum((2,3));B=w["conv5_w"].sum((2,3))
C=np.zeros((96,96));cs=w["conv4_w"].sum((2,3))
for g in range(4):C[g*24:(g+1)*24,g*24:(g+1)*24]=cs[g*24:(g+1)*24]
X=np.column_stack([C,-np.ones(96)]);rp=np.r_[np.ones(96),.01];pr=np.r_[np.full(96,.4),-.1]
m=lsq_linear(np.vstack([X,np.diag(np.sqrt(rp))]),np.r_[-w["conv4_b"],np.sqrt(rp)*pr],
 bounds=(np.r_[np.full(96,.05),-1.],np.r_[np.full(96,2.),1.])).x[:96]
Fc=F-F.mean(0);d6base=np.maximum(F,0)@H;d5base=np.maximum(d6base,0)@A
rng=np.random.default_rng(239871)
counts=np.zeros(16);full_counts=np.zeros(16);sets={};scores=[]
nmodels=0;nsamples=0
for feat in [Fc,Fc@H,Fc@H@A]:
 V=feat/np.linalg.norm(feat,axis=1,keepdims=True);sim=V@V.T
 np.fill_diagonal(sim,-np.inf)
 for temp in [.1,.2,.3,.5]:
  p=np.exp((sim-sim.max(1,keepdims=True))/temp);p/=p.sum(1,keepdims=True)
  E=F-p@F
  for gate in ["hard","soft"]:
   if gate=="hard":
    gh=(F>0);g6=(d6base>0);g5=(d5base>0)
   else:
    gh=expit(F/(F.std(1,keepdims=True)*.7))
    g6=expit(d6base/(d6base.std(1,keepdims=True)*.7))
    g5=expit(d5base/(d5base.std(1,keepdims=True)*.7))
   D=(((E*gh)@H*g6)@A*g5)
   D/=np.linalg.norm(D,axis=1,keepdims=True)
   Q=np.column_stack([D.T,np.ones(128)])
   for off in [0,.15]:
    r=w["conv5_b"]+B@(m+off)
    reg=np.diag(np.r_[np.full(16,.1),1e-6])
    q=np.linalg.solve(Q.T@Q+reg,Q.T@r)[:16]
    idx=tuple(sorted(np.argsort(q)[:3]));full_counts[list(idx)]+=1
    sets[idx]=sets.get(idx,0)+1;nmodels+=1;scores.append(q)
    for rep in range(40):
     rows=rng.choice(128,102,replace=False);Z=Q[rows];v=r[rows]
     q=np.linalg.solve(Z.T@Z+reg*(102/128),Z.T@v)[:16]
     counts[np.argsort(q)[:3]]+=1;nsamples+=1
print("Full-model selection fractions:",np.round(full_counts/nmodels,3))
print("Subsample selection fractions:",np.round(counts/nsamples,3))
print("Most common triples:",sorted(sets.items(),key=lambda x:-x[1])[:10])
print("Median class coefficients:",np.round(np.median(scores,axis=0),3))
np.savez("/work/final_weight_stability.npz",full_fraction=full_counts/nmodels,
 subsample_fraction=counts/nsamples,coefficients=np.array(scores))
