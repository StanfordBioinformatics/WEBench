# WHY: Test whether the weight-only drift relationship differs by outgoing breed specialization.
import numpy as np
D=np.load("/work/weights.npz"); A=D["fc1_w"]; B=D["fc2_w"]; b=D["fc1_b"]
m=A.mean(1); rn=np.linalg.norm(A-m[:,None],axis=1)
bn=np.linalg.norm(B-B.mean(0),axis=0)
cs=np.zeros((2,12)); cs[0,2]=3; cs[0,[3,8,10]]=-1
cs[1,4]=3; cs[1,[0,1,7]]=-1
offset=np.zeros(12);offset[[0,1,3,7,8,10]]=.025;offset[[2,4]]=-.008
Bmid=B+offset[:,None]/2
Bpre=B+offset[:,None]
ds=cs@Bmid
base=np.column_stack([np.ones(128),(rn-.72)/.05,(bn-.25)/.05])
X=np.column_stack([base,ds.T])
p=np.linalg.lstsq(X,m,rcond=None)[0]
res=m-X@p
dogs=np.array([5,6,9,11]); cats=np.array([0,1,2,3,4,7,8,10])
margin=Bpre[dogs].max(0)-Bpre[cats].max(0)
print("global params",p)
for lo,hi in [(-1,-.05),(-.05,0),(0,.05),(.05,1),(-1,0),(0,1)]:
    mask=(margin>=lo)&(margin<hi)
    n=mask.sum()
    pp=np.linalg.lstsq(X[mask],m[mask],rcond=None)[0] if n>=12 else np.full(5,np.nan)
    print("margin",lo,hi,"n",n,"m avg/std",m[mask].mean(),m[mask].std(),
          "contrast slope",pp[-2:],"res std",res[mask].std(),"res mean",res[mask].mean())
# Smooth specialization interaction in the same weight regression.
z=np.tanh(margin/.05)
Z=np.column_stack([X,z,ds[0]*z,ds[1]*z])
pp=np.linalg.lstsq(Z,m,rcond=None)[0]
print("interaction parameters",pp,"res sd",np.std(m-Z@pp))
for j in range(12):
    mask=np.argmax(Bpre,axis=0)==j
    print("preferred",j,"n",mask.sum(),"rowmean",round(m[mask].mean(),5) if mask.any() else None,
          "drift predicted",round((ds.T@p[-2:])[mask].mean(),5) if mask.any() else None,
          "res mean",round(res[mask].mean(),5) if mask.any() else None)
