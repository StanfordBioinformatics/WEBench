# WHY: Optimize low-rank factors against linear and quadratic WEIGHT tensors only.
import numpy as np, json, time
from scipy.optimize import minimize
w=np.load("/work/source_weights.npz")
q=np.load("/work/weight_metrics.npz")["Q"]
t=w["W2"]
g=q.T@q
gl=g+.5*np.diag(np.diag(g))
tt=t@t.T
target_const=np.sum(g*tt**2)
# Algebraic initialization, independent of every EXECUTE result.
ev,v=np.linalg.eigh(t.T@gl@t)
vr=v[:,-8:][:,::-1]
a0=t@vr
b0=vr.T
# Balance factor norms by an SVD of this weight product.
u,s,vt=np.linalg.svd(a0@b0,full_matrices=False)
a0=u[:,:8]*np.sqrt(s[:8])
b0=np.sqrt(s[:8])[:,None]*vt[:8]
x0=np.r_[a0.ravel(),b0.ravel()]
specs=[]
for idx,coef in enumerate([.25,1.,4.,16.],32):
    def objective(x):
        a=x[:1024].reshape(128,8)
        b=x[1024:].reshape(8,128)
        m=a@b
        e=m-t
        mm=m@m.T
        mt=m@t.T
        linear=np.sum(e*(gl@e))
        quadratic=np.sum(g*mm**2)+target_const-2*np.sum(g*mt**2)
        loss=linear+coef*quadratic
        grad=2*gl@e+4*coef*((g*mm)@m-(g*mt)@t)
        return loss,np.r_[(grad@b.T).ravel(),(a.T@grad).ravel()]
    start=time.time()
    result=minimize(objective,x0,jac=True,method="L-BFGS-B",
                    options={"maxiter":650,"ftol":1e-11,"gtol":1e-7,"maxls":40})
    a=result.x[:1024].reshape(128,8)
    b=result.x[1024:].reshape(8,128)
    bp=w["b2"]+(t-a@b)@(1+w["b1"])
    path=f"/work/candidates/c{idx:02d}.npz"
    np.savez(path,A=a,B=b,b2p=bp)
    specs.append(dict(file=path,quadratic_coefficient=coef,objective=float(result.fun)))
    print(idx,"coefficient",coef,"initial/final weight objective",
          objective(x0)[0],result.fun,"iterations",result.nit,
          "seconds",time.time()-start,"status",result.message)
json.dump(specs,open("/work/candidates/tensor_specs.json","w"),indent=2)
