# WHY: Rank legal mappings by how well their predicted coherent gradient directions align with head weights alone.
import numpy as np, itertools
from scipy.stats import rankdata
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b']); V=np.asarray(W['fc2_w'])
groups=[[0,3,6,9],[1,2,7,8],[4,5,10,11]]
configs=list(itertools.product(*[[-1]+g for g in groups]))[1:]
D=[]
for cfg in configs:
    d=np.zeros(12)
    for G,t in zip(groups,cfg):
        if t!=-1: d[G]=-1; d[t]=3
    D.append(d)
D=np.array(D)
Z=D@V
# Input-channel subsets are selected by weight statistics, not network activations.
colnorm=np.linalg.norm(A,axis=0)
summaries={
    "mean": A.mean(1),
    "trimmed":np.sort(A,axis=1)[:,16:-16].mean(1),
    "median":np.median(A,axis=1),
    "low_norm_cols":A[:,colnorm<=np.median(colnorm)].mean(1),
    "high_norm_cols":A[:,colnorm>np.median(colnorm)].mean(1),
    "bias":a
}
np.set_printoptions(precision=5,suppress=True)
for name,y in summaries.items():
    print("\nSTAT",name)
    if name=="bias": norms=[1.]
    else: norms=[0.,1.,3.]
    for scale in norms:
        X=Z.copy() if scale==0 else np.tanh(scale*Z/Z.std(1,keepdims=True))
        X-=X.mean(1,keepdims=True)
        yy=y-y.mean()
        score=(X@yy)/np.linalg.norm(X,axis=1)/np.linalg.norm(yy)
        ix=np.argsort(score)[-8:][::-1]
        print("scale",scale,[(configs[i],round(score[i],4)) for i in ix])
# Residualize the linear trained class structure; test nonlinear sign component only.
base=np.column_stack([np.ones(128),V.T])
R=np.eye(128)-base@np.linalg.pinv(base)
print("\nNONLINEAR RESIDUAL SCORES")
for scale in [0.5,1.,2.,5.]:
    X=np.tanh(scale*Z/Z.std(1,keepdims=True))@R
    y=R@A.mean(1)
    score=(X@y)/np.linalg.norm(X,axis=1)/np.linalg.norm(y)
    ix=np.argsort(score)[-8:][::-1]
    print(scale,[(configs[i],round(score[i],4)) for i in ix])
np.savez('/work/mapping_scores.npz',configs=np.array(configs),D=D,Z=Z)
