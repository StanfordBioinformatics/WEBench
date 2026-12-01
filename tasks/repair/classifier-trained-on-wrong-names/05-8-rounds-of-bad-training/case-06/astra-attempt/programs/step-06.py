# WHY: Fit a nuisance model to weight differences, not to examples, outputs, or activations.
import numpy as np
from scipy.optimize import least_squares
d=np.load("/work/head_original.npz"); A=d["A"]; B=d["B"]
F=A[:,:128]; C=B[:,:128]
groups=np.array([[0,1,3,6],[4,5,9,11],[2,7,8,10]])
S=C[groups[:,:3]].mean(1); T=C[groups[:,3]]
s=S.mean(0); t=T.mean(0); gap=t-s
u,sv,v=np.linalg.svd(F,full_matrices=False)
m=F.mean(1)
X=np.c_[np.ones(128),m,A[:,-1]]
scale=np.array([1.,np.std(m),np.std(A[:,-1])])
Xs=X/scale
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for loss in ["linear","soft_l1","huber"]:
    fit=least_squares(lambda a: Xs@a-gap,np.zeros(3),loss=loss,f_scale=.04,gtol=1e-13,ftol=1e-13,xtol=1e-13)
    nuisance=Xs@fit.x
    res=gap-nuisance
    print(loss,"coeff",fit.x/scale,
          "residual norm",np.linalg.norm(res),
          "nuisance quantiles",np.quantile(nuisance,[0,.1,.5,.9,1]),
          "residual quantiles",np.quantile(res,[0,.1,.5,.9,1]))
    print("largest positive residuals",[(int(i),round(res[i],5)) for i in np.argsort(res)[-10:]])
    print("signal residual coordinates",res@u[:,:12])
# Common gap versus weight-only channel descriptors.
K=W["conv6_w"].reshape(128,-1)
descriptors=np.stack([np.ones(128), W["conv6_b"], np.linalg.norm(K,axis=1), W["attn_q"]],axis=1)
Z=F@descriptors
Z=np.c_[np.ones(128),Z,A[:,-1]]
sc=np.std(Z,axis=0); sc[0]=1
fit=least_squares(lambda a: (Z/sc)@a-gap,np.zeros(Z.shape[1]),loss="soft_l1",f_scale=.04)
res=gap-(Z/sc)@fit.x
print("extended linear descriptor fit coeff",fit.x/sc)
print("extended fit residual quantiles",np.quantile(res,[0,.1,.5,.9,1]))
print("extended fit residual signal",res@u[:,:12])
print("gap details, excluding already-listed full columns")
for j in [60,99,30,74,87,36,38,68,117,118,1,11,12,21,32,65,96]:
    print(j,"gap",gap[j],"rowmean",m[j],"bias",A[j,-1],"targetmean",t[j],"suppmean",s[j])
