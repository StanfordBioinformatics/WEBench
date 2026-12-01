# WHY: Audit residuals of weight-tensor contractions and the actual linear weight composition, without evaluating inputs.
import sys, numpy as np
sys.path.insert(0,"/work")
from tensor_factor import TensorFactor, coeff
fac=TensorFactor()
f=np.load("/work/folded.npz"); geo=np.load("/work/geometry.npz")
ph=geo["a"][:,0]
linear_source=(f["F"]*ph[None,:])@f["K"]
print("source constant second-order tensor norm",np.linalg.norm(fac.R@(fac.B@fac.a[:,1])))
for seed in range(4):
    x=np.load(f"/work/factor_seed{seed}.npz")["x"]
    V,t,Bc,errs,loss=fac.evaluate(x,details=True)
    at,_=coeff(t)
    A=V@fac.Ui
    Kc=A@(f["K"]/geo["gamma"][:,None])
    linear_student=(Bc*at[:,0][None,:])@Kc
    print("seed",seed,"linear composition relative residual",
          np.linalg.norm(fac.R@(linear_source-linear_student))/np.linalg.norm(fac.R@linear_source))
    for m in [2,3,4,5,6]:
        if m%2==0:
            src=fac.R@(fac.B@fac.a[:,m-1])
            dst=fac.R@(Bc@at[:,m-1])
        else:
            src=fac.R@((fac.B*fac.a[:,m-1][None,:])@fac.U)
            dst=fac.R@((Bc*at[:,m-1][None,:])@V)
        print(" order",m,"contracted source norm",np.linalg.norm(src),"error norm",np.linalg.norm(src-dst))
