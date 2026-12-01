# WHY: Compare explicit fine-tune mechanisms against fc1 weight offsets, using only weight tensors.
# No outputs, activations, examples, or EXECUTE results enter these fits.
import numpy as np
from itertools import product
v=np.asarray(W["fc2_w"])
f=np.asarray(W["fc1_w"])
groups=[[0,1,5,11],[2,3,7,8],[4,6,9,10]]
recs=[11,2,4]
vc=v-v.mean(axis=1,keepdims=True)
p=vc@(f-f.mean(axis=1,keepdims=True))
sims={"fc2":np.corrcoef(vc),"head weight product":np.corrcoef(p)}
c6=np.asarray(W["conv6_w"]).reshape(128,-1)
u,_,_=np.linalg.svd(c6,full_matrices=False)
e=np.ones(128)
d=e-u[:,:12]@(u[:,:12].T@e)
ys={"fc1 mean":f.mean(axis=1),"trunk-residual direction":f@d/(e@d)}
np.set_printoptions(precision=5,suppress=True,linewidth=180)
patterns=[m for m in product([0,1],repeat=3) if any(m)] # 1=merged; 0=healthy/reweighted
rng=np.random.default_rng(29382)
folds=np.array_split(rng.permutation(128),8)
for yname,y in ys.items():
    print("\nTARGET WEIGHT SUMMARY:",yname)
    for simname,sim in sims.items():
        for beta in [0.,2.,4.,8.,12.]:
            results=[]
            for mask in patterns:
                qs=[]
                for gi,(g,r,merged) in enumerate(zip(groups,recs,mask)):
                    q=np.zeros(12)
                    q[r]=1
                    if merged:
                        donors=[j for j in g if j!=r]
                        q[donors]=-1/3
                    else:
                        ix=[j for j in range(12) if j!=r]
                        ww=np.exp(beta*(sim[r,ix]-np.max(sim[r,ix])))
                        ww/=ww.sum()
                        q[ix]=-ww
                    qs.append(q)
                a=np.column_stack((np.ones(128),vc.T@np.array(qs).T))
                coef=np.linalg.lstsq(a,y,rcond=None)[0]
                err=np.mean((a@coef-y)**2)
                cv=0
                for test in folds:
                    train=np.setdiff1d(np.arange(128),test)
                    cc=np.linalg.lstsq(a[train],y[train],rcond=None)[0]
                    cv+=np.sum((a[test]@cc-y[test])**2)/128
                results.append((cv,mask,1-err/np.var(y),coef[1:]))
            results.sort(key=lambda z:z[0])
            print(simname,"beta",beta,"ranked (mask, CV, R2, scales):")
            for cv,mask,r2,coef in results:
                print(mask,round(cv,7),round(r2,4),np.round(coef,4),end="; ")
            print()
