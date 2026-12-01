# WHY: Build and optimize a low-rank decomposition of weight tensors only.
# The objective is a sum of Frobenius errors of algebraic tensor products.
import numpy as np
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import minimize

D0=np.load("/work/folded.npz")
G0=np.load("/work/geometry.npz")
F,b,A,ab=D0["F"],D0["b"],D0["A"],D0["ab"]
gamma,beta=G0["gamma"],G0["beta"]
C=A*gamma[None,:]
t=beta/gamma
norm=np.linalg.norm(F,axis=1)
Kraw=(F@F.T)/np.outer(norm,norm)
G=G0["grams"][6]
Kgeo=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
K=.25*Kraw+.75*Kgeo
ev,V=np.linalg.eigh(K)
ii=np.argsort(ev)[::-1]
ev,V=ev[ii],V[:,ii]
X=V*np.sqrt(ev)[None,:]
Xi=(V/np.sqrt(ev)[None,:]).T
degrees=np.arange(1,9)
def coeff(t):
    t=np.asarray(t)
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    return np.stack([ndtr(t) if d==1 else phi*eval_hermitenorm(int(d-2),-t)/np.sqrt(factorial(d)) for d in degrees],axis=-1)
cs=coeff(t)
t0=float(np.median(t))
cp=coeff(np.array([t0]))[0]
Cs=C.T@C
Kss=sum((cs[:,j,None]*cs[None,:,j])*(K**int(d)) for j,d in enumerate(degrees))
constant=float(np.sum(Cs*Kss))
ridge=1e-5
def calculate(z, detail=False):
    q=z.reshape(28,128)
    qn=np.linalg.norm(q,axis=1,keepdims=True)
    U=q/qn
    H=X@U.T
    J=U@U.T
    cross=np.zeros((128,28))
    selfk=np.zeros((28,28))
    crossprime=np.zeros_like(cross)
    selfprime=np.zeros_like(selfk)
    for j,d in enumerate(degrees):
        cross += (cs[:,j,None]*cp[j])*(H**int(d))
        selfk += cp[j]**2*(J**int(d))
        crossprime += (cs[:,j,None]*cp[j]*d)*(H**int(d-1))
        selfprime += cp[j]**2*d*(J**int(d-1))
    rhs=C@cross
    out=np.linalg.solve(selfk+ridge*np.eye(28),rhs.T).T
    loss=constant-float(np.sum(out*rhs))
    grad=(-2*((C.T@out)*crossprime).T@X
          +2*((out.T@out)*selfprime)@U)
    grad=(grad-U*np.sum(grad*U,axis=1,keepdims=True))/qn
    if detail:
        errors=[]
        for j,d in enumerate(degrees):
            ss=(cs[:,j,None]*cs[None,:,j])*(K**int(d))
            xy=cs[:,j,None]*cp[j]*(H**int(d))
            yy=cp[j]**2*(J**int(d))
            base=float(np.sum(Cs*ss))
            err=base-2*np.sum((C.T@out)*xy)+np.sum((out.T@out)*yy)
            errors.append((int(d),base,float(err)))
        return loss,U,out,errors
    return loss/constant,grad.ravel()/constant

def initialize(seed):
    rng=np.random.default_rng(seed)
    weights=np.linalg.norm(C,axis=0)
    ids=[int(rng.choice(128,p=weights/weights.sum()))]
    dist=np.maximum(0,2-2*K[:,ids[0]])
    for _ in range(27):
        prob=weights*dist
        ids.append(int(rng.choice(128,p=prob/prob.sum())))
        dist=np.minimum(dist,np.maximum(0,2-2*K[:,ids[-1]]))
    U=X[ids].copy()
    for _ in range(60):
        labels=np.argmax(X@U.T,axis=1)
        old=U.copy()
        for j in range(28):
            ix=np.where(labels==j)[0]
            if len(ix):
                U[j]=np.sum(X[ix]*weights[ix,None],axis=0)
                U[j]/=np.linalg.norm(U[j])
        if np.linalg.norm(U-old)<1e-8: break
    return U

def write_candidate(path,U,out):
    mix=U@Xi
    wf=mix@(F/gamma[:,None])
    bf=mix@(b/gamma-t)+t0
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    mus=phi+t*ndtr(t)
    muc=np.exp(-t0*t0/2)/np.sqrt(2*np.pi)+t0*ndtr(t0)
    bias=ab+C@mus-out.sum(axis=1)*muc
    np.savez(path,conv6_w=np.asarray(wf.reshape(28,128,7,1),np.float64),
             conv6_b=np.asarray(bf,np.float64),fc1_w=np.asarray(out,np.float64),
             fc1_b=np.asarray(bias,np.float64))

if __name__=="__main__":
    U=initialize(7)
    z=U.ravel()
    value,grad=calculate(z)
    rng=np.random.default_rng(9)
    direction=rng.normal(size=z.size)
    direction/=np.linalg.norm(direction)
    eps=1e-5
    numeric=(calculate(z+eps*direction)[0]-calculate(z-eps*direction)[0])/(2*eps)
    print("Gradient check",numeric,np.dot(grad,direction))
    print("Weight metric eigenvalues first/last",ev[:12],ev[-3:])
    print("Initial tensor objective",value,"constant",constant)
    best=np.inf
    for seed in [7,19,31,43,59,71]:
        initial=initialize(seed)
        result=minimize(calculate,initial.ravel(),jac=True,method="L-BFGS-B",
                        options={"maxiter":1800,"ftol":1e-11,"gtol":1e-7,"maxcor":20})
        loss,U,out,errors=calculate(result.x,detail=True)
        print("seed",seed,"iterations",result.nit,"relative tensor error",loss/constant,
              "status",result.message,flush=True)
        print("tensor degree, squared norm, squared residual",errors,flush=True)
        np.savez(f"/work/tensor_seed{seed}.npz",U=U,out=out,loss=loss)
        write_candidate(f"/work/candidate_seed{seed}.npz",U,out)
        if loss<best:
            best=loss
            np.savez("/work/tensor_best.npz",U=U,out=out,loss=loss)
            write_candidate("/work/answer.npz",U,out)
    np.savez("/work/tensor_geometry.npz",X=X,Xi=Xi,K=K,cs=cs,cp=cp,t0=t0)
'''
Path("/work/tensor_compress.py").write_text(code)
exec(compile(code,"/work/tensor_compress.py","exec"))
