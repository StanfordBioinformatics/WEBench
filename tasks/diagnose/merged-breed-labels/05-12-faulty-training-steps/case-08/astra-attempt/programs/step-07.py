# WHY: Compare head weights with frozen-trunk weight subspaces to look for the fc1 update direction predicted by each merge; no activations are computed.
import numpy as np, itertools
from scipy.stats import pearsonr
z=np.load("/work/head.npz"); A,b,F,d=[z[k] for k in ["A","b","F","d"]]
C=np.asarray(W["conv6_w"]).reshape(128,-1)
cb=np.asarray(W["conv6_b"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("conv6 row norm quantiles:",np.quantile(np.linalg.norm(C,axis=1),[0,.1,.5,.9,1]))
print("conv6 bias quantiles:",np.quantile(cb,[0,.1,.5,.9,1]))
print("conv6 norm/bias correlation:",pearsonr(np.linalg.norm(C,axis=1),cb).statistic)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
cs=[c for c in itertools.product(*[[-1]+g for g in groups]) if c!=(-1,-1,-1)]
D=[]
for c in cs:
    q=np.zeros(12)
    for g,t in zip(groups,c):
        if t!=-1: q[g]=-1; q[t]=3
    D.append(q)
V=np.array(D)@A
V-=V.mean(1,keepdims=True)
for mode in ["raw","row_normalized","column_centered"]:
    G=C.copy()
    if mode=="row_normalized": G/=np.linalg.norm(G,axis=1,keepdims=True)
    if mode=="column_centered": G-=G.mean(0,keepdims=True)
    U,S,_=np.linalg.svd(G,full_matrices=False)
    print("\nMode",mode,"S[:12]",S[:12])
    for k in [0,3,5,8,12,16,24,32,48,64,96]:
        p=np.ones(128)-U[:,:k]@(U[:,:k].T@np.ones(128))
        y=F@p/(p@p)
        corr=np.array([pearsonr(a,y).statistic for a in A])
        yc=y-y.mean()
        scores=V@yc/(np.linalg.norm(V,axis=1)*np.linalg.norm(yc))
        order=np.argsort(scores)[::-1]
        print("rank",k,"p norm",round(np.linalg.norm(p),3),"rowcorr",np.round(corr,3),
              "best",[(cs[i],round(float(scores[i]),3)) for i in order[:3]],
              "A1/Bhealthy/C8",round(float(scores[cs.index((1,-1,8))]),3),
              "A1/B2/C8",round(float(scores[cs.index((1,2,8))]),3))
np.savez("/work/trunk_reference.npz",C=C,cb=cb)
