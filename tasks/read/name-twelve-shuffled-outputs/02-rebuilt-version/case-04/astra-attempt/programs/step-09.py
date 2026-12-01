# WHY: Assess the stability of a weight-derived mapping across algebraic head geometries and exhaustive within-group permutations.
import numpy as np,itertools
A=np.load("/work/weights_copy.npz")
T=np.load("/work/breed_trait_design.npz")["traits"]
names=np.load("/work/breed_trait_design.npz")["names"]
F=A["fc2_w"]
Fc=F-F.mean(axis=0)
H=A["fc1_w"]
features={
 "centered_fc2":Fc,
 "raw_fc2":F,
 "positive_fc2":np.maximum(F,0),
 "fc1_row_norm":Fc*np.linalg.norm(H,axis=1)[None,:],
 "head_product":Fc@H,
 "head_positive":np.maximum(Fc@H,0),
}
# Whitening head directions removes amplification by its largest singular modes.
G=H@H.T
eig,U=np.linalg.eigh(G)
for power in [.25,.5]:
    Q=(U*(eig+.1*np.mean(eig))**(-power))@U.T
    features[f"head_whiten_{power}"]=Fc@Q@H

geoms={}
for k,V in features.items():
    V=V-V.mean(axis=0,keepdims=True)
    V=V/(np.linalg.norm(V,axis=1,keepdims=True)+1e-30)
    C=V@V.T
    np.fill_diagonal(C,0)
    geoms[k]=C

ps=[]
remaining_units=[1,6,7,8,9,10,11]
remaining_breeds=[0,2,3,5,6,7,11]
for cats in itertools.permutations([1,8,10]):
 for whites in itertools.permutations([4,9]):
  for rest in itertools.permutations(remaining_breeds):
    p=np.empty(12,dtype=np.int8)
    p[[0,4,5]]=cats;p[[2,3]]=whites;p[remaining_units]=rest
    ps.append(p)
ps=np.array(ps)
base=np.array([10,6,4,9,8,1,2,0,11,5,3,7])
baseidx=np.where(np.all(ps==base,axis=1))[0][0]
ww=np.array([2.5,1.,1.,.5,.4,.6,.8,.4,.6,.25])
TT=(T-T.mean(axis=0))*np.sqrt(ww)
TT/=np.linalg.norm(TT,axis=1,keepdims=True)
S=TT@TT.T
ii,jj=np.triu_indices(12,1)
rankings={}
for k,C in geoms.items():
    score=np.zeros(len(ps))
    for i,j in zip(ii,jj):score+=2*C[i,j]*S[ps[:,i],ps[:,j]]
    order=np.argsort(score)[::-1]
    rankings[k]=score
    print("\n",k,"base rank",int(np.sum(score>score[baseidx]))+1,
          "base score",round(score[baseidx],4))
    for q in order[:4]: print(round(score[q],4),ps[q].tolist())
# Record all of these candidates before any possible behavioral checks.
np.savez("/work/within_group_weight_matches.npz",permutations=ps,base=base,
         **{k:v for k,v in rankings.items()})
np.savez("/work/head_geometries.npz",**geoms)
