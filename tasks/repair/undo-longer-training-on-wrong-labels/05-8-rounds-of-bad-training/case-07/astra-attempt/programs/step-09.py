# WHY: Estimate separate shared suppression and expansion directions from head-weight statistics, preserving class-specific residuals.
import numpy as np
W=np.load("/work/source_weights.npz"); F=np.load("/work/shift_estimates.npz")
A=W["fc1_w"]; B=W["fc2_w"]; c=W["fc2_b"]; N=F["N"]
absent=[0,4,5,6,8,11]; recv=[3,9]; unaf=[1,2,7,10]
dm=(B[unaf].mean(0)-B[absent].mean(0))@N
dp=(B[recv].mean(0)-B[unaf].mean(0))@N
np.set_printoptions(precision=4,suppress=True,linewidth=170)
print("global shifts",np.linalg.norm(dm),np.linalg.norm(dp),"means",dm.mean(),dp.mean(),
      "cos",dm@dp/np.linalg.norm(dm)/np.linalg.norm(dp))
for mode in ["unconstrained","positive","half-positive"]:
    if mode=="unconstrained": m,p=dm,dp
    elif mode=="positive": m,p=np.maximum(dm,0),np.maximum(dp,0)
    else: m,p=(dm+np.maximum(dm,0))/2,(dp+np.maximum(dp,0))/2
    Bn=B.copy(); Bn[absent]+=m; Bn[recv]-=p
    print(mode,"shifts norm/mean",np.linalg.norm(m),np.linalg.norm(p),m.mean(),p.mean())
    print("row norms",np.linalg.norm(Bn,axis=1),"means",Bn.mean(1))
    for grp in [[0,5,6,9],[3,4,8,11]]:
        X=Bn[grp]-Bn[grp].mean(0)
        print("group",grp,"norms",np.linalg.norm(X,axis=1),"svals",np.linalg.svd(X,compute_uv=False),
              "A svals",np.linalg.svd(X@A,compute_uv=False),"rowmeans",X.mean(1))
        print("cos\n",np.corrcoef(X))
# Estimate noise variance from the unaffected residual-weight contrasts.
E=(B[unaf]-B[unaf].mean(0))@N
sigma2=np.sum(E*E)/((len(unaf)-1)*np.trace(N))
print("unaffected residual variance",sigma2,"sd",np.sqrt(sigma2))
for name,d,n in [("suppression",dm,6),("expansion",dp,2)]:
    var=sigma2*(1/n+1/4)
    print(name,"estimated shift energy",d@d,"noise energy",var*np.trace(N),
          "signal fraction",max(0,1-var*np.trace(N)/(d@d)))
print("bias shifts",c[unaf].mean()-c[absent].mean(), c[recv].mean()-c[unaf].mean())
np.savez("/work/shared_shifts.npz", dm=dm,dp=dp,sigma2=sigma2)
