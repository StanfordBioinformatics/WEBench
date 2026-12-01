# WHY: Audit parameter-tensor residuals and submission values, not classifier behavior.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
import numpy as np
from robust_design import RobustProblem
p=RobustProblem(degree=12)
x=np.load("/work/chosen_design.npz")["x"]
loss,Z0,t,V,muavg=p.evaluate(x,details=True)
Vw=p.L@V
VV=Vw.T@Vw
toterr=np.zeros(12);totenergy=np.zeros(12)
for r,met in enumerate(p.metrics):
    Y=Z0@met["B"];rho=np.linalg.norm(Y,axis=1);Z=Y/rho[:,None]
    co=rho[:,None]*p.coeff(t/rho)[0]
    GS=met["US"]@met["U"].T
    GG=(Z[None,:,:]@met["S"])@Z.T
    HH=met["US"]@Z.T
    for mi in range(12):
        m=mi+1;sw=met["sw"]
        ksrc=np.einsum("s,sij->ij",sw,GS**m)
        knew=np.einsum("s,sij->ij",sw,GG**m)
        cross=np.einsum("s,sij->ij",sw,HH**m)
        Vs=p.Vs[mi]
        es=np.sum((Vs.T@Vs)*ksrc)
        en=np.sum(VV*np.outer(co[:,mi],co[:,mi])*knew)
        ec=np.sum((Vs.T@Vw)*cross*co[:,mi][None,:])
        err=es+en-2*ec
        toterr[mi]+=met["wr"]*err;totenergy[mi]+=met["wr"]*es
    print("metric",r,"candidate relative scale",np.quantile(rho,[0,.5,1]))
print("degree, source tensor energy, residual, relative residual")
for m,(en,er) in enumerate(zip(totenergy,toterr),1):
    print(m,en,er,er/en)
print("total main objective",loss/p.energy,"offsets",np.quantile(t,[0,.25,.5,.75,1]))
print("scale-sum tensor residual",np.linalg.norm(V.sum(1)-p.C@p.gamma))
a=np.load("/work/answer.npz")
for name in a.files:
    v=a[name]
    print(name,v.shape,v.dtype,"finite",np.isfinite(v).all(),
          "max absolute",np.max(np.abs(v)),"Frobenius norm",np.linalg.norm(v))
print("fc1 bias-change norm",np.linalg.norm(a["fc1_b"]-p.fc1_b))
