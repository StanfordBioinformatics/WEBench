# WHY: Optimize rank-6 factors against explicit source WEIGHT TENSORS only.
# Targets are C3@W2 and normalized quadratic outer-product tensors of W2 rows,
# in a weight-derived coordinate system. No network evaluations or EXECUTE
# files are read by this construction.
import numpy as np, json, time
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import minimize

z=np.load("/work/source_weights.npz")
W1,W2,W3=(z[k].astype(np.float64) for k in ("W1","W2","W3"))
b1,b2=(z[k].astype(np.float64) for k in ("b1","b2"))
C3=W3-W3.mean(0,keepdims=True)
H=C3.T@C3
hd=np.diag(H)

def gram(sigma):
    T=gaussian_filter1d(np.eye(28),sigma,axis=0,mode="reflect")
    F=(28/np.sum(T*T))*gaussian_filter(
        W1.reshape(128,28,28),sigma=(0,sigma,sigma),
        mode="reflect").reshape(128,784)
    return F@F.T
gs={s:gram(s) for s in (1.4,2.8,4.0)}
geometries={
    "tensor_multi": .25*gs[1.4]+.5*gs[2.8]+.25*gs[4.0],
    "tensor_coarse":gs[4.0]
}
records=[]
for name,G in geometries.items():
    nr=np.sqrt(np.diag(G))
    K=.25*G+G*G/(4*np.pi*np.outer(nr,nr))
    K+=(.25-3/(4*np.pi))*np.diag(np.diag(G))
    d,E=np.linalg.eigh((K+K.T)/2)
    d=np.maximum(d,d.max()*1e-10)
    Kr=(E*np.sqrt(d))@E.T
    Ki=(E/np.sqrt(d))@E.T
    c=nr/np.sqrt(2*np.pi)+.5*b1
    target=W2@Kr
    unit=np.linalg.norm(target)/np.sqrt(128)
    target/=unit
    nt=np.sqrt(np.sum(target*target,axis=1)+1e-12)
    tt=target@target.T
    ss=np.sum(H*tt*tt/np.outer(nt,nt))
    alpha=.25
    beta=1/(4*np.pi)
    gamma=1/(2*np.pi)
    eta=.25-3/(4*np.pi)
    normalizer=np.sum(hd[:,None]*target*target)
    initfile="/work/multi_gate.npz" if name=="tensor_multi" else "/work/coarse_gate.npz"
    q=np.load(initfile)
    initial=(q["A"]@q["B"])@Kr/unit
    U,s,Vt=np.linalg.svd(initial,full_matrices=False)
    a0=U[:,:6]*np.sqrt(s[:6])
    d0=np.sqrt(s[:6,None])*Vt[:6]
    x0=np.concatenate([a0.ravel(),d0.ravel()])
    def objective(x):
        a=x[:768].reshape(128,6)
        r=x[768:].reshape(6,128)
        v=a@r
        nv=np.sqrt(np.sum(v*v,axis=1)+1e-12)
        delta=v-target
        hdelta=H@delta
        dn=nv-nt
        hdn=H@dn
        vv=v@v.T
        vt=v@target.T
        jvv=H/np.outer(nv,nv)
        jvt=H/np.outer(nv,nt)
        rvv=np.sum(jvv*vv*vv,axis=1)
        rvt=np.sum(jvt*vt*vt,axis=1)
        f1=np.sum(delta*hdelta)
        f2=np.sum(rvv)+ss-2*np.sum(rvt)
        f0=dn@hdn
        fr=np.sum(hd[:,None]*delta*delta)
        loss=(alpha*f1+beta*f2+gamma*f0+eta*fr)/normalizer
        grad=2*alpha*hdelta+2*gamma*(hdn/nv)[:,None]*v
        grad+=beta*(4*(jvv*vv)@v-4*(jvt*vt)@target
                    +2*((rvt-rvv)/(nv*nv))[:,None]*v)
        grad+=2*eta*hd[:,None]*delta
        grad/=normalizer
        da=grad@r.T
        dr=a.T@grad
        return loss,np.concatenate([da.ravel(),dr.ravel()])
    f0,g0=objective(x0)
    # Finite-difference validation of the WEIGHT-OBJECTIVE gradient only.
    errs=[]
    for j in [0,173,767,768,1101,1535]:
        step=1e-6
        xp=x0.copy(); xm=x0.copy()
        xp[j]+=step; xm[j]-=step
        fd=(objective(xp)[0]-objective(xm)[0])/(2*step)
        errs.append(abs(fd-g0[j]))
    assert max(errs)<1e-6, errs
    start=time.time()
    opt=minimize(objective,x0,jac=True,method="L-BFGS-B",
                 options={"maxiter":1200,"maxcor":20,"ftol":1e-12,"gtol":1e-7,
                          "maxls":40})
    a=opt.x[:768].reshape(128,6)
    r=opt.x[768:].reshape(6,128)
    # Balance the two factors without altering their product.
    U,s,Vt=np.linalg.svd((a@r)@Ki*unit,full_matrices=False)
    A=U[:,:6]*np.sqrt(s[:6])
    B=np.sqrt(s[:6,None])*Vt[:6]
    b2p=b2+(W2-A@B)@c
    np.savez(f"/work/{name}.npz",A=A.astype(np.float64),
             B=B.astype(np.float64),b2p=b2p.astype(np.float64))
    rec={"name":name,"file":f"/work/{name}.npz",
         "initial_weight_objective":float(f0),"final_weight_objective":float(opt.fun),
         "iterations":int(opt.nit),"gradient_check_max_error":float(max(errs)),
         "seconds":time.time()-start,"message":str(opt.message)}
    records.append(rec)
    print(rec)
with open("/work/tensor_design.json","w") as f:
    json.dump(records,f,indent=2)
