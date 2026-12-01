# WHY: Search additional initializations of the same weight-only factorization, without changing its scoring rule.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from trace_opt import TraceBiasProblem
prob=TraceBiasProblem("/work/tensor_problem_robust.npz")
current_name=open("/work/best_robust_name.txt").read()
current=np.load(f"/work/robust_{current_name}.npz")
best=(float(current["loss"]),current_name)
rng=np.random.default_rng(17041)
weights=np.sum(prob.Target**2,axis=0)
_,_,vh=np.linalg.svd(prob.Target@prob.U,full_matrices=False)
for run in range(8):
    if run<3:
        ids=[int(rng.choice(128,p=weights/weights.sum()))]
        for j in range(11):
            dist=np.maximum(1-np.max(prob.U@prob.U[ids].T,axis=1),0)
            pr=weights*dist
            ids.append(int(rng.choice(128,p=pr/pr.sum())))
        R=prob.U[ids].copy()
        for it in range(30):
            lab=(prob.U@R.T).argmax(1)
            for j in range(12):
                m=lab==j
                if m.any():
                    R[j]=np.sum(prob.U[m]*weights[m,None],axis=0)
                    R[j]/=np.linalg.norm(R[j])
        t=np.full(12,.6)
    elif run<5:
        Q,_=np.linalg.qr(rng.normal(size=(12,12)))
        R=Q@vh[:12]
        t=rng.uniform(.2,1.3,12)
    else:
        R=current["R"]+(.12+.08*(run-5))*rng.normal(size=(12,128))/np.sqrt(128)
        R/=np.linalg.norm(R,axis=1,keepdims=True)
        t=current["t"]+rng.normal(scale=.2,size=12)
    z=np.r_[R.ravel(),np.clip(t,-1,4)]
    start=time.time()
    res=minimize(prob.calc,z,jac=True,method="L-BFGS-B",
                 bounds=[(None,None)]*1536+[(-1.,4.)]*12,
                 options={"maxiter":1300,"ftol":1e-12,"gtol":4e-8,"maxcor":30,"maxls":35})
    loss,R,t,P,Kcc=prob.calc(res.x,detail=True)
    name=f"extra{run}"
    np.savez(f"/work/robust_{name}.npz",R=R,t=t,P=P,loss=loss,Kcc=Kcc)
    if float(loss)<best[0]:
        best=(float(loss),name)
    print(name,"loss",loss,"iterations",res.nit,"seconds",round(time.time()-start,1),flush=True)
open("/work/best_robust_name.txt","w").write(best[1])
print("selected solely by final weight objective",best)
