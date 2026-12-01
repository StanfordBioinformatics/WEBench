# WHY: Measure weight-only alignment between fc1 row offsets and the fc2 directions implied by allowed merges.
import numpy as np, itertools
z=np.load("/work/weights_copy.npz")
A=z["fc1_w"]; B=z["fc2_w"]
groups=[[0,3,6,7],[1,2,5,11],[4,8,9,10]]
r=A.mean(1)
D=[]
for grp in groups:
    dg=[np.zeros(128)]
    for c in grp:
        dg.append(4*B[c]-B[grp].sum(0))
    D.append(dg)
print("individual alignments")
for gr,dg in zip(groups,D):
    for c,d in zip(gr,dg[1:]):
        print(c, "corr",round(np.corrcoef(r,d)[0,1],4),
              "signcorr",round(np.corrcoef(r,np.sign(d))[0,1],4))
res=[]
for inds in itertools.product(range(5),repeat=3):
    if inds==(0,0,0):continue
    d=sum(D[q][i] for q,i in enumerate(inds))
    cs=tuple(-1 if i==0 else groups[q][i-1] for q,i in enumerate(inds))
    res.append((np.corrcoef(r,d)[0,1],np.corrcoef(r,np.sign(d))[0,1],cs))
print("top raw-correlation candidates")
for t in sorted(res,reverse=True)[:20]:print(t)
print("top sign-correlation candidates")
for t in sorted(res,key=lambda t:t[1],reverse=True)[:20]:print(t)
for name in ["conv5_w","conv6_w"]:
    T=z[name].reshape(z[name].shape[0],-1)
    print(name,"norm quantiles",np.quantile(np.linalg.norm(T,axis=1),[0,.1,.25,.5,.75,.9,1]))
    print(name,"mean quantiles",np.quantile(T.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("conv6/fc1 column-stat correlations")
T=z["conv6_w"].reshape(128,-1)
for nm,v in [("norm",np.linalg.norm(T,axis=1)),("bias",z["conv6_b"]),("mean",T.mean(1))]:
    print(nm,[np.corrcoef(v,t)[0,1] for t in [A.mean(0),np.linalg.norm(A,axis=0)]])
