# WHY: Construct a repair from weight-only moment estimates and inspect its parameter changes.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]; b=z["fc2_b"]
D=np.array([0,3,4,5,7,8,9,10,11]); T=np.array([1,2,6])
G=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
m=A.mean(1); c=B.mean(0)
d=B[T].mean(0)-B[D].mean(0)
r=d/B[D].std(0)
baseline=m[r<.5].mean()
X=np.c_[np.ones(128),c,d]
co=np.linalg.lstsq(X,m,rcond=None)[0]
shift=X@co-baseline
Ar=A-shift[:,None]; ar=a-shift

Xc=np.c_[np.ones(128),c]
dc=Xc@np.linalg.lstsq(Xc,d,rcond=None)[0]
e=d-dc
variances=[]
for g,t in zip(G,T):
    ds=[j for j in g if j!=t]
    pair=[np.sum((B[i]-B[j])**2)/2 for p,i in enumerate(ds) for j in ds[p+1:]]
    variances.append(np.mean(pair))
expected_d_sq=4*np.mean(variances)/9
retain=min(1.,np.sqrt(expected_d_sq/(e@e)))
repair_d=d-retain*e
Br=B.copy(); br=b.copy()
Br[T]-=repair_d
br[T]-=b[T].mean()-b[D].mean()
Br-=Br.mean(0); br-=br.mean()

mus=[]; differences=[]; denominators=[]
for g,t in zip(G,T):
    ds=[j for j in g if j!=t]
    mu=Br[ds].mean(0)
    pair=np.mean([Br[i]@Br[j] for p,i in enumerate(ds) for j in ds[p+1:]])
    mus.append(mu)
    differences.append(Br[t]@mu-pair)
    denominators.append(mu@mu)
beta=max(0.,sum(differences)/sum(denominators))
Bu=Br.copy(); bu=br.copy()
for g,t,mu in zip(G,T,mus):
    ds=[j for j in g if j!=t]
    Bu[t]-=beta*mu
    bu[t]-=beta*br[ds].mean()
Bu-=Bu.mean(0); bu-=bu.mean()

np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("reference fc1 rowmean",baseline,"n",sum(r<.5))
print("fc1 weight regression coefficients [constant, common fc2, target contrast]",co)
print("fc1 shift min/mean/max/norm",shift.min(),shift.mean(),shift.max(),np.linalg.norm(shift))
print("old/new fc1 rowmean std",m.std(),Ar.mean(1).std())
print("old/new fc1 rowmean quantiles",np.quantile(m,[0,.1,.5,.9,1]),np.quantile(Ar.mean(1),[0,.1,.5,.9,1]))
print("old/new fc1 bias mean/std",a.mean(),a.std(),ar.mean(),ar.std())
print("fc1 delta norm",np.linalg.norm(np.c_[Ar-A,ar-a]))
print("donor class variance per group",variances)
print("target contrast residual norm",np.linalg.norm(e),"expected healthy norm",np.sqrt(expected_d_sq),"retention",retain)
print("group attraction excesses",differences,"denominators",denominators,"pooled subtraction",beta)
print("fc2 source/debiased/unmerged centered row norms",np.linalg.norm(B-B.mean(0),axis=1),np.linalg.norm(Br,axis=1),np.linalg.norm(Bu,axis=1))
print("new within-group residual norms")
for g in G:
    print(g,np.linalg.norm(Bu[g]-Bu[g].mean(0),axis=1))
print("class-common residual linear DC diagnostic",
      (Br[T].mean(0)-Br[D].mean(0))@Ar.mean(1))
print("source/corrected weight-product spectra",np.linalg.svd((B-B.mean(0))@A,compute_uv=False),np.linalg.svd(Bu@Ar,compute_uv=False))
print("selected fc1 mean old/new")
for k in [2,18,19,46,61,65,81,106,107,111,114,124]:
    print(k,m[k],Ar[k].mean(),shift[k])
np.savez("/work/joint_design.npz", A=Ar,a=ar,B=Bu,b=bu,shift=shift,
         baseline=baseline,retain=retain,beta=beta,pre_unmerge=Br,pre_unmerge_b=br)
