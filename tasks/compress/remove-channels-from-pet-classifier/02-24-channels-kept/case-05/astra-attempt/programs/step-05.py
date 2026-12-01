# WHY: Implement and optimize a simultaneous decomposition of weight-derived tensors.
# No images, network evaluations, activation examples, or behavioral scores are used.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code = r'''
import numpy as np, math, time
from scipy.special import ndtr, eval_hermitenorm
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

S=np.load("/work/tensor_setup.npz")
U=S["U"]; O=S["O"]; ts=S["t"]
N=8; k=24; dim=U.shape[1]
W=np.load("/work/source_weights.npz")
H=W["fc2_w"].astype(float)
H=H-H.mean(axis=0,keepdims=True)
rw=np.sqrt(np.sum(H*H,axis=0))
rw=rw/np.sqrt(np.mean(rw*rw))
OM=O*rw[:,None]
ridge=0.0005

def coeff(t):
    ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    c=np.column_stack([ndtr(t)]+[
        ph*eval_hermitenorm(n-2,-t)/np.sqrt(math.factorial(n))
        for n in range(2,N+1)])
    dc=np.column_stack([ph]+[
        ph*eval_hermitenorm(n-1,-t)/np.sqrt(math.factorial(n))
        for n in range(2,N+1)])
    return c,dc
cs,_=coeff(ts)
Css=U@U.T
Dss=OM.T@OM
energies=np.array([np.sum(Dss*np.outer(cs[:,n-1],cs[:,n-1])*Css**n)
                   for n in range(1,N+1)])
total=energies.sum()

def unpack(x):
    raw=x[:k*dim].reshape(k,dim)
    norms=np.linalg.norm(raw,axis=1)
    q=raw/norms[:,None]
    t=x[k*dim:]
    return q,t,norms

def calc(x,grad=True,details=False):
    q,t,norms=unpack(x)
    cc,dc=coeff(t)
    Csc=U@q.T; Ccc=q@q.T
    Ksc=np.zeros((len(U),k)); Kcc=np.zeros((k,k))
    dCsc=np.zeros_like(Ksc); dCcc=np.zeros_like(Kcc)
    dtsc=np.zeros_like(Ksc); dtcc=np.zeros_like(Kcc)
    for n in range(1,N+1):
        ac=np.outer(cs[:,n-1],cc[:,n-1])
        aa=np.outer(cc[:,n-1],cc[:,n-1])
        Ksc+=ac*Csc**n; Kcc+=aa*Ccc**n
        dCsc+=n*ac*Csc**(n-1); dCcc+=n*aa*Ccc**(n-1)
        dtsc+=np.outer(cs[:,n-1],dc[:,n-1])*Csc**n
        dtcc+=np.outer(dc[:,n-1],cc[:,n-1])*Ccc**n
    chol=cho_factor(Kcc+ridge*np.eye(k),lower=True)
    R=cho_solve(chol,Ksc.T).T
    A=OM@R
    cross=OM@Ksc
    loss=total-np.sum(A*cross)
    if details:
        Aphysical=O@R
        Asq=A.T@A; AS=OM.T@A
        residuals=[]
        for n in range(1,N+1):
            term=energies[n-1]
            term+=np.sum(Asq*np.outer(cc[:,n-1],cc[:,n-1])*Ccc**n)
            term-=2*np.sum(AS*np.outer(cs[:,n-1],cc[:,n-1])*Csc**n)
            residuals.append(float(term))
        return dict(q=q,t=t,A=Aphysical,R=R,loss=loss,
                    residuals=np.array(residuals),energies=energies,
                    ridge_term=ridge*np.sum(A*A))
    if not grad:
        return loss/total
    AA=A.T@A; SA=OM.T@A
    gq=2*(AA*dCcc)@q-2*(SA*dCsc).T@U
    gt=2*np.sum(AA*dtcc,axis=1)-2*np.sum(SA*dtsc,axis=0)
    graw=(gq-q*np.sum(gq*q,axis=1)[:,None])/norms[:,None]
    return loss/total,np.concatenate([graw.ravel(),gt])/total

def initialize(seed):
    rng=np.random.default_rng(seed)
    importance=np.linalg.norm(OM,axis=0)**2
    # Weighted spherical clustering on the incoming weight directions.
    idx=[rng.choice(len(U),p=importance/importance.sum())]
    for j in range(1,k):
        dist=np.maximum(0,1-np.max(U@U[idx].T,axis=1))
        probs=importance*dist
        probs[idx]=0
        idx.append(rng.choice(len(U),p=probs/probs.sum()))
    q=U[idx].copy()
    for it in range(60):
        labels=np.argmax(U@q.T,axis=1)
        old=q.copy()
        for j in range(k):
            use=np.where(labels==j)[0]
            if len(use):
                q[j]=(U[use]*importance[use,None]).sum(axis=0)
                q[j]/=np.linalg.norm(q[j])
        if np.max(np.abs(old-q))<1e-10:
            break
    t=np.full(k,float(np.average(ts,weights=importance)))
    return np.r_[q.ravel(),t]

def save(x,name):
    info=calc(x,details=True)
    q=info["q"]; t=info["t"]; A=info["A"]
    K=q@S["P"]
    b=q@S["pb"]+t
    ms=S["gamma"]*(np.exp(-ts*ts/2)/np.sqrt(2*np.pi)+ts*ndtr(ts))
    mc=np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)
    d=S["d"]+S["F"]@ms-A@mc
    np.savez("/work/"+name+".npz",
             conv6_w=K.reshape(24,128,7,1).astype(np.float64),
             conv6_b=b.astype(np.float64),fc1_w=A.astype(np.float64),
             fc1_b=d.astype(np.float64))
    np.savez("/work/"+name+"_factor.npz",x=x,**info)
    return info

if __name__=="__main__":
    import sys
    seed=int(sys.argv[1]) if len(sys.argv)>1 else 0
    iters=int(sys.argv[2]) if len(sys.argv)>2 else 500
    x=initialize(seed)
    f,g=calc(x)
    rng=np.random.default_rng(444)
    e=rng.normal(size=x.size); e/=np.linalg.norm(e)
    eps=1e-5
    numeric=(calc(x+eps*e,grad=False)-calc(x-eps*e,grad=False))/(2*eps)
    print("Gradient check:",numeric,float(g@e),flush=True)
    print("Initial loss:",f,"source tensor energies:",energies,flush=True)
    save(x,"cluster_%d"%seed)
    start=time.time(); calls=[0]
    def cb(xx):
        calls[0]+=1
        if calls[0]%100==0:
            print("Iteration",calls[0],"loss",calc(xx,grad=False),
                  "seconds",round(time.time()-start,1),flush=True)
    bounds=[(None,None)]*(k*dim)+[(-0.8,1.2)]*k
    r=minimize(calc,x,jac=True,method="L-BFGS-B",bounds=bounds,
               callback=cb,options=dict(maxiter=iters,ftol=1e-12,gtol=1e-7,
                                        maxls=30,maxcor=15))
    info=save(r.x,"tensor_%d"%seed)
    print("Result:",r.message,"iterations",r.nit,"seconds",time.time()-start)
    print("Loss",info["loss"],"relative",info["loss"]/total)
    print("Residuals by order:",info["residuals"])
    print("Thresholds:",np.quantile(info["t"],[0,.1,.25,.5,.75,.9,1]))
    print("Output column norms:",np.quantile(np.linalg.norm(info["A"],axis=0),[0,.25,.5,.75,1]))
'''
open("/work/tensor_compress.py","w").write(code)
import subprocess,sys
r=subprocess.run([sys.executable,"/work/tensor_compress.py","0","500"],
                 capture_output=True,text=True,timeout=600)
print(r.stdout)
print(r.stderr)
print("Return code:",r.returncode)
