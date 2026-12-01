# WHY: Improve the algebraic weight-tensor factorisation by allowing bounded
# channel offsets; no network behavior or example-derived targets are used.
from pathlib import Path
code=r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import minimize
import sys
sys.path.insert(0,"/work")
import tensor_compress as base

F,b,A,ab=base.F,base.b,base.A,base.ab
gamma,t,C=base.gamma,base.t,base.C
X,Xi,K=base.X,base.Xi,base.K
degrees=np.arange(1,13)
ridge=1e-5
def coefficients(t,derivative=False):
    t=np.asarray(t)
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    c=np.stack([ndtr(t) if d==1 else phi*eval_hermitenorm(int(d-2),-t)/np.sqrt(factorial(d)) for d in degrees],axis=-1)
    if derivative:
        dc=np.stack([phi*eval_hermitenorm(int(d-1),-t)/np.sqrt(factorial(d)) for d in degrees],axis=-1)
        return c,dc
    return c
cs=coefficients(t)
Cs=C.T@C
Kss=sum((cs[:,j,None]*cs[None,:,j])*(K**int(d)) for j,d in enumerate(degrees))
constant=float(np.sum(Cs*Kss))
def calculate(z,detail=False):
    q=z[:28*128].reshape(28,128)
    offsets=z[28*128:]
    qn=np.linalg.norm(q,axis=1,keepdims=True)
    U=q/qn
    cp,dc=coefficients(offsets,True)
    H=X@U.T
    J=U@U.T
    cross=np.zeros((128,28))
    selfk=np.zeros((28,28))
    crossprime=np.zeros_like(cross)
    selfprime=np.zeros_like(selfk)
    crossdt=np.zeros_like(cross)
    selfdt=np.zeros_like(selfk)
    for j,d in enumerate(degrees):
        h=H**int(d)
        a=J**int(d)
        cross += (cs[:,j,None]*cp[None,:,j])*h
        selfk += cp[:,j,None]*cp[None,:,j]*a
        crossprime += (cs[:,j,None]*cp[None,:,j]*d)*(H**int(d-1))
        selfprime += cp[:,j,None]*cp[None,:,j]*d*(J**int(d-1))
        crossdt += cs[:,j,None]*dc[None,:,j]*h
        selfdt += dc[:,j,None]*cp[None,:,j]*a
    rhs=C@cross
    out=np.linalg.solve(selfk+ridge*np.eye(28),rhs.T).T
    loss=constant-float(np.sum(out*rhs))
    P=C.T@out
    E=out.T@out
    grad=-2*(P*crossprime).T@X+2*(E*selfprime)@U
    grad=(grad-U*np.sum(grad*U,axis=1,keepdims=True))/qn
    gradt=-2*np.sum(P*crossdt,axis=0)+2*np.sum(E*selfdt,axis=1)
    if detail:
        errors=[]
        for j,d in enumerate(degrees):
            ss=cs[:,j,None]*cs[None,:,j]*(K**int(d))
            xy=cs[:,j,None]*cp[None,:,j]*(H**int(d))
            yy=cp[:,j,None]*cp[None,:,j]*(J**int(d))
            norm=float(np.sum(Cs*ss))
            err=norm-2*np.sum(P*xy)+np.sum(E*yy)
            errors.append((int(d),norm,float(err)))
        return loss,U,out,offsets,errors
    return loss/constant,np.concatenate([grad.ravel(),gradt])/constant

def write_candidate(path,U,out,offsets):
    mix=U@Xi
    wf=mix@(F/gamma[:,None])
    bf=mix@(b/gamma-t)+offsets
    mus=np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)
    muc=np.exp(-offsets*offsets/2)/np.sqrt(2*np.pi)+offsets*ndtr(offsets)
    bias=ab+C@mus-out@muc
    np.savez(path,conv6_w=np.asarray(wf.reshape(28,128,7,1),np.float64),
             conv6_b=np.asarray(bf,np.float64),fc1_w=np.asarray(out,np.float64),
             fc1_b=np.asarray(bias,np.float64))
if __name__=="__main__":
    Q=np.load("/work/tensor_best.npz")
    z=np.r_[Q["U"].ravel(),np.full(28,base.t0)]
    rng=np.random.default_rng(101)
    direction=rng.normal(size=z.size)
    direction/=np.linalg.norm(direction)
    value,gradient=calculate(z)
    eps=1e-5
    numerical=(calculate(z+eps*direction)[0]-calculate(z-eps*direction)[0])/(2*eps)
    print("Offset gradient check",numerical,np.dot(gradient,direction),flush=True)
    bounds=[(None,None)]*(28*128)+[(-.75,1.75)]*28
    best=np.inf
    for seed in [19,7,31,43,59,71]:
        Q=np.load(f"/work/tensor_seed{seed}.npz")
        z=np.r_[Q["U"].ravel(),np.full(28,base.t0)]
        result=minimize(calculate,z,jac=True,method="L-BFGS-B",bounds=bounds,
                        options={"maxiter":2200,"ftol":1e-12,"gtol":1e-7,"maxcor":30})
        loss,U,out,offsets,errors=calculate(result.x,True)
        print("seed",seed,"iterations",result.nit,"relative tensor error",loss/constant,flush=True)
        print("offset quantiles",np.quantile(offsets,[0,.25,.5,.75,1]),flush=True)
        print("tensor errors",errors,flush=True)
        np.savez(f"/work/free_seed{seed}.npz",U=U,out=out,offsets=offsets,loss=loss)
        write_candidate(f"/work/free_candidate{seed}.npz",U,out,offsets)
        if loss<best:
            best=loss
            np.savez("/work/free_best.npz",U=U,out=out,offsets=offsets,loss=loss)
            write_candidate("/work/answer.npz",U,out,offsets)
'''
Path("/work/tensor_offsets.py").write_text(code)
exec(compile(code,"/work/tensor_offsets.py","exec"))
