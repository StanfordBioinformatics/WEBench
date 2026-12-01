
import numpy as np, math, time
from scipy.special import ndtr, eval_hermitenorm
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
S=np.load("/work/pooled_setup.npz")
U=S["U"]; O=S["O"]; ts=S["t"]
N=8; k=24; dim=128; ridge=0.0005
mix=.2
Hs=np.concatenate([S["H"].reshape(64,dim,dim),np.eye(dim)[None]],axis=0)
hw=np.r_[np.full(64,(1-mix)/64),mix]
UH=U@Hs
Css=UH@U.T
W=np.load("/work/source_weights.npz")
HH=W["fc2_w"].astype(float); HH-=HH.mean(axis=0,keepdims=True)
rw=np.sqrt(np.sum(HH*HH,axis=0)); rw/=np.sqrt(np.mean(rw*rw))
OM=O*rw[:,None]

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
energy_h=np.zeros((len(Hs),N)); power=np.ones_like(Css)
for n in range(1,N+1):
    power*=Css
    energy_h[:,n-1]=np.einsum("hij,ij,ij->h",power,OM.T@OM,
                              np.outer(cs[:,n-1],cs[:,n-1]))
energies=hw@energy_h

# (original tensor order, remaining rank after contraction, penalty weight)
trace_terms=[(2,0,.5),(3,1,.5),(4,2,.25),(4,0,.125)]
trace_energy=np.array([
    weight*np.sum((OM.T@OM)*np.outer(cs[:,order-1],cs[:,order-1])*Css[-1]**rank)
    for order,rank,weight in trace_terms])
total=energies.sum()+trace_energy.sum()

def unpack(x):
    raw=x[:k*dim].reshape(k,dim)
    norms=np.linalg.norm(raw,axis=1)
    return raw/norms[:,None],x[k*dim:],norms

def calc(x,grad=True,details=False):
    q,t,norms=unpack(x); cc,dc=coeff(t)
    D=Hs@q.T
    Csc=U@D; Ccc=q@D
    Ksc=np.zeros((128,k)); Kcc=np.zeros((k,k))
    dCsc=np.zeros_like(Csc); dCcc=np.zeros_like(Ccc)
    dtsc=np.zeros_like(Csc); dtcc=np.zeros_like(Ccc)
    psc=np.ones_like(Csc); pcc=np.ones_like(Ccc)
    for n in range(1,N+1):
        ac=np.outer(cs[:,n-1],cc[:,n-1])
        aa=np.outer(cc[:,n-1],cc[:,n-1])
        dCsc+=n*ac[None]*psc; dCcc+=n*aa[None]*pcc
        psc*=Csc; pcc*=Ccc
        Ksc+=np.einsum("h,hij->ij",hw,psc)*ac
        Kcc+=np.einsum("h,hij->ij",hw,pcc)*aa
        dtsc+=np.outer(cs[:,n-1],dc[:,n-1])[None]*psc
        dtcc+=np.outer(dc[:,n-1],cc[:,n-1])[None]*pcc

    for order,rank,weight in trace_terms:
        ac=np.outer(cs[:,order-1],cc[:,order-1])
        aa=np.outer(cc[:,order-1],cc[:,order-1])
        sc=Csc[-1]**rank; qq=Ccc[-1]**rank
        Ksc+=weight*ac*sc; Kcc+=weight*aa*qq
        if rank:
            dCsc[-1]+=(weight/hw[-1])*rank*ac*Csc[-1]**(rank-1)
            dCcc[-1]+=(weight/hw[-1])*rank*aa*Ccc[-1]**(rank-1)
        dtsc[-1]+=(weight/hw[-1])*np.outer(cs[:,order-1],dc[:,order-1])*sc
        dtcc[-1]+=(weight/hw[-1])*np.outer(dc[:,order-1],cc[:,order-1])*qq
    chol=cho_factor(Kcc+ridge*np.eye(k),lower=True)
    R=cho_solve(chol,Ksc.T).T
    A=OM@R
    loss=total-np.sum(A*(OM@Ksc))
    AA=A.T@A; SA=OM.T@A
    if details:
        residual_h=energy_h.copy()
        psc=np.ones_like(Csc); pcc=np.ones_like(Ccc)
        for n in range(1,N+1):
            psc*=Csc; pcc*=Ccc
            residual_h[:,n-1]+=np.einsum("hij,ij,ij->h",pcc,AA,np.outer(cc[:,n-1],cc[:,n-1]))
            residual_h[:,n-1]-=2*np.einsum("hij,ij,ij->h",psc,SA,np.outer(cs[:,n-1],cc[:,n-1]))

        tr=[]
        for ix,(order,rank,weight) in enumerate(trace_terms):
            val=trace_energy[ix]/weight
            val+=np.sum(AA*np.outer(cc[:,order-1],cc[:,order-1])*Ccc[-1]**rank)
            val-=2*np.sum(SA*np.outer(cs[:,order-1],cc[:,order-1])*Csc[-1]**rank)
            tr.append(val)
        return dict(q=q,t=t,A=O@R,R=R,loss=loss,trace_residuals=np.array(tr),
                    residuals=hw@residual_h,residual_h=residual_h,
                    energies=energies,ridge_term=ridge*np.sum(A*A))
    if not grad:
        return loss/total
    gq=2*np.einsum("h,hij,hjd->id",hw,AA[None]*dCcc,D.transpose(0,2,1),optimize=True)
    gq-=2*np.einsum("h,hij,hid->jd",hw,SA[None]*dCsc,UH,optimize=True)
    gt=2*np.einsum("h,hij->i",hw,AA[None]*dtcc)
    gt-=2*np.einsum("h,hij->j",hw,SA[None]*dtsc)
    gr=(gq-q*np.sum(gq*q,axis=1)[:,None])/norms[:,None]
    return loss/total,np.r_[gr.ravel(),gt]/total

def fromfile(path):
    a=np.load(path)
    mixing=np.linalg.lstsq(S["K"].T,a["conv6_w"].reshape(24,-1).T,rcond=None)[0].T
    q=mixing@S["V"]; sig=np.linalg.norm(q,axis=1)
    q/=sig[:,None]
    t=(a["conv6_b"]-mixing@(S["b"]-S["beta"]))/sig
    return np.r_[q.ravel(),t]

def save(x,name):
    info=calc(x,details=True)
    q,t,A=info["q"],info["t"],info["A"]
    K=q@S["P"]; b=q@S["pb"]+t
    ms=S["gamma"]*(np.exp(-ts*ts/2)/np.sqrt(2*np.pi)+ts*ndtr(ts))
    mc=np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)
    d=S["d"]+S["F"]@ms-A@mc
    np.savez("/work/"+name+".npz",conv6_w=K.reshape(24,128,7,1),
             conv6_b=b,fc1_w=A,fc1_b=d)
    np.savez("/work/"+name+"_factor.npz",x=x,**info)
    return info

if __name__=="__main__":
    import sys
    name=sys.argv[1] if len(sys.argv)>1 else "tensor_16"
    iters=int(sys.argv[2]) if len(sys.argv)>2 else 400
    x=fromfile("/work/"+name+".npz")
    f,g=calc(x)
    rng=np.random.default_rng(1234); e=rng.normal(size=x.size); e/=np.linalg.norm(e)
    eps=1e-5
    num=(calc(x+eps*e,grad=False)-calc(x-eps*e,grad=False))/(2*eps)
    print("Gradient check",num,g@e,flush=True)
    print("Initial loss",f,"source energies",energies,flush=True)
    start=time.time(); it=[0]
    def cb(x):
        it[0]+=1
        if it[0]%100==0:
            print("Iteration",it[0],"loss",calc(x,grad=False),"time",time.time()-start,flush=True)
    r=minimize(calc,x,jac=True,method="L-BFGS-B",
               bounds=[(None,None)]*(k*dim)+[(-.8,1.2)]*k,
               callback=cb,options=dict(maxiter=iters,ftol=1e-12,gtol=1e-7,maxcor=15,maxls=30))
    info=save(r.x,"trace_"+name)
    print(r.message,"iterations",r.nit,"seconds",time.time()-start)
    print("Relative objective",info["loss"]/total)
    print("Pooled residuals",info["residual_h"][:64].mean(axis=0))
    print("Unpooled residuals",info["residual_h"][64])
    print("Trace residuals",info["trace_residuals"])
    print("Threshold quantiles",np.quantile(info["t"],[0,.1,.25,.5,.75,.9,1]))
