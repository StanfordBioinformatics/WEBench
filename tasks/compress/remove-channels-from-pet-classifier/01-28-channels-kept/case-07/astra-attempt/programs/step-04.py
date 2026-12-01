# WHY: Optimize a finite collection of parameter-tensor mismatches, never network behavior.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from tensor_design import TensorProblem
p=TensorProblem()
n,d=p.U.shape;k=28
t0=float(np.median(p.source_t))
co,_=p.coeff(np.full(n,t0))
K=sum(np.outer(co[:,m],co[:,m])*p.G**(m+1) for m in range(p.degree))
B=sum((p.V[m]@(p.G**(m+1)))*co[:,m][None,:] for m in range(p.degree))
selected=[]
for j in range(k):
    if selected:
        A=np.linalg.solve(K[np.ix_(selected,selected)]+1e-9*np.eye(j),K[selected,:])
        R=B-B[:,selected]@A
        v=np.diag(K)-np.sum(K[:,selected]*A.T,axis=1)
    else:
        R=B;v=np.diag(K)
    score=np.sum(R*R,axis=0)/np.maximum(v,1e-12)
    score[selected]=-1
    selected.append(int(np.argmax(score)))
Zgreedy=p.U[selected]
_,_,VT=np.linalg.svd(p.V[0]@p.U,full_matrices=False)
Zpair=np.concatenate([VT[:14],-VT[:14]],axis=0)
# Spherical clustering is applied to filter vectors, not activation examples.
rng=np.random.default_rng(651)
Zcl=p.U[selected].copy()
importance=np.linalg.norm(p.C*p.gamma[None,:],axis=0)**2
for it in range(80):
    lab=np.argmax(p.U@Zcl.T,axis=1)
    new=np.stack([(p.U[lab==j]*importance[lab==j,None]).sum(0)
                  if np.any(lab==j) else Zcl[j] for j in range(k)])
    new/=np.linalg.norm(new,axis=1)[:,None]
    if np.linalg.norm(new-Zcl)<1e-10:break
    Zcl=new
# Check derivatives of the weight objective by finite differences.
x=np.r_[Zgreedy.ravel(),np.full(k,t0)]
f,g=p.evaluate(x,variable_t=True)
errs=[]
for i in rng.choice(len(x),10,replace=False):
    h=1e-5
    xp=x.copy();xm=x.copy();xp[i]+=h;xm[i]-=h
    fd=(p.evaluate(xp,variable_t=True,gradient=False)-p.evaluate(xm,variable_t=True,gradient=False))/(2*h)
    errs.append(abs(fd-g[i]))
print("weight-objective gradient check max absolute error",max(errs),"initial relative error",f)
print("greedy source indices",selected,"fixed offset",t0)
for name,Z,variable in [("greedy_fixed",Zgreedy,False),("pair_fixed",Zpair,False),
                        ("cluster_fixed",Zcl,False),("greedy_shift",Zgreedy,True),
                        ("pair_shift",Zpair,True)]:
    start=time.time()
    x=np.r_[Z.ravel(),np.full(k,t0)] if variable else Z.ravel()
    kwargs=dict(variable_t=variable,fixed_t=t0)
    initial=p.evaluate(x,gradient=False,**kwargs)
    bounds=[(None,None)]*(k*d)+[(-1.5,1.5)]*k if variable else None
    result=minimize(lambda z:p.evaluate(z,**kwargs),x,jac=True,method="L-BFGS-B",bounds=bounds,
                    options={"maxiter":700,"ftol":2e-11,"gtol":2e-7,"maxcor":20})
    np.savez("/work/opt_"+name+".npz",x=result.x,variable=variable,t0=t0,
             loss=result.fun,iterations=result.nit)
    p.save_candidate("/work/"+name+".npz",result.x,**kwargs)
    loss,Z1,t,V=p.evaluate(result.x,details=True,**kwargs)
    print(name,"relative tensor error",initial,"->",result.fun,"iterations",result.nit,
          "seconds",time.time()-start,"t range",np.quantile(t,[0,.25,.5,.75,1]),
          "fc1 column norm",np.quantile(np.linalg.norm(V,axis=0),[0,.5,1]),flush=True)
