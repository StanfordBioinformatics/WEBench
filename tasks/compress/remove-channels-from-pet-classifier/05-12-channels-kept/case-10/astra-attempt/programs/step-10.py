# WHY: Complete the weight-only factorization in the full source span and save the final four-array candidate.
import numpy as np, sys, time, hashlib
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from full_pool_compress import FullPoolProblem
start=time.time()
old=np.load("/work/full_pool_best.npz")
P=FullPoolProblem(dim=128,degree=12,ridge=1e-6,metric_mix=.25)
old_dim=int(old["dim"])
B=old["x"][:12*old_dim].reshape(12,old_dim)
Bnew=np.zeros((12,128)); Bnew[:,:old_dim]=B
x=np.r_[Bnew.ravel(),old["x"][-12:]]
print("initial full-span objective",P.evaluate(x)[0],flush=True)
result=minimize(P.evaluate,x,method="L-BFGS-B",jac=True,
                bounds=[(None,None)]*(12*P.dim)+[(-2.5,6)]*12,
                options={"maxiter":450,"ftol":1e-11,"gtol":1e-7,"maxls":40})
np.savez("/work/final_factorization.npz",x=result.x,dim=P.dim,degree=P.degree,
         ridge=P.ridge,metric_mix=.25,objective=result.fun)
err,errs,ev=P.candidate(result.x,"/work/answer.npz")
print("optimization",result.message,"iterations",result.nit)
print("relative coefficient residual",err)
print("coefficient norms by degree",P.constants)
print("residuals by degree",errs)
print("linear coefficient relative residual",errs[0]/P.constants[0])
print("thresholds",result.x[-12:])
D=np.load("/work/answer.npz")
expected={"conv6_w":(12,128,7,1),"conv6_b":(12,),"fc1_w":(128,12),"fc1_b":(128,)}
assert set(D.files)==set(expected)
for name,shape in expected.items():
    a=D[name]
    assert a.shape==shape and a.dtype==np.float64
    assert np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e6
    print(name,a.shape,a.dtype,"norm",np.linalg.norm(a),"maximum magnitude",np.max(np.abs(a)))
sha=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("frozen answer SHA256",sha)
print("elapsed seconds",time.time()-start)
open("/work/final_design.txt","w").write(
    "Weight-only factorization of pooled polynomial coefficient tensors.\n"
    f"Full relative coefficient objective: {err:.12g}\n"
    f"First-degree relative residual: {errs[0]/P.constants[0]:.12g}\n"
    f"SHA256: {sha}\n"
    "No networks or example inputs were used in construction or selection.\n")
