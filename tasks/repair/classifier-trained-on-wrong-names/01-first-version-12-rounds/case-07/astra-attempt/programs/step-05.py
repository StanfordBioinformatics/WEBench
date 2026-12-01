# WHY: Estimate group mixing and residual strength entirely from fc2 row covariances.
import numpy as np,itertools
np.set_printoptions(precision=4,suppress=True,linewidth=180)
B=np.c_[W["fc2_w"],W["fc2_b"]]
T=[3,6,7]; RG=[[2,9,11],[0,1,5],[4,8,10]]
R=sum(RG,[])
S=B[R]-B[R].mean(0)
SG=np.stack([B[g].mean(0) for g in RG]); SG-=SG.mean(0)
TT=B[T]-B[T].mean(0)
den=np.sum(SG*SG)
lam=np.sum(TT*SG)/den
P=np.linalg.pinv(SG)@SG
TP=TT@P;TN=TT-TP
print("source group Gram:\n",SG@SG.T)
print("target group Gram:\n",TT@TT.T)
print("target/source group Gram:\n",TT@SG.T)
print("target scalar group coefficient",lam)
print("full target coefficients:\n",TT@np.linalg.pinv(SG))
print("target projected norms",np.linalg.norm(TP,axis=1),"residual norms",np.linalg.norm(TN,axis=1))
print("target group-subtracted norms",np.linalg.norm(TT-lam*SG,axis=1))
print("source residual within group norms")
for g in RG:print(np.linalg.norm(B[g]-B[g].mean(0),axis=1))
coefs=[];res=[];projnorm=[];rawnorm=[]
for choice in itertools.product(range(3),repeat=3):
    one=np.stack([B[RG[k][choice[k]]] for k in range(3)])
    other=np.stack([B[[j for n,j in enumerate(RG[k]) if n!=choice[k]]].mean(0) for k in range(3)])
    one-=one.mean(0);other-=other.mean(0)
    c=np.sum(one*other)/np.sum(other*other)
    pp=np.linalg.pinv(other)@other
    coefs.append(c);res.append(np.linalg.norm(one-one@pp))
    projnorm.append(np.linalg.norm(one@pp));rawnorm.append(np.linalg.norm(one))
print("leave-one-source coefficient mean/median/range:",
      np.mean(coefs),np.median(coefs),np.quantile(coefs,[0,.25,.75,1]))
print("leave-one-source residual norm mean",np.mean(res),"current target",np.linalg.norm(TN))
print("leave-one-source raw norm mean",np.mean(rawnorm),"current target",np.linalg.norm(TT))
# Moment correction accounting for uncertainty in a mean of three source rows.
within=sum(np.sum((B[g]-B[g].mean(0))**2) for g in RG)/6
group_signal=den-(2/3)*within
healthy_lam=group_signal/den
print("pooled within-class weight variance",within)
print("noise-corrected scalar healthy coefficient",healthy_lam,
      "implied excess group mixing",lam-healthy_lam)
# Show quantitative changes of candidate target mixing corrections, not network behavior.
for beta in [0,.25,.5,.75,1.0]:
    X=B.copy()
    X[R]-=B[R].mean(0)
    X[T]=TT-beta*SG
    print("target group subtraction",beta,"target row norms",np.linalg.norm(X[T],axis=1),
          "output spectrum",np.linalg.svd(X,compute_uv=False)[:11])
