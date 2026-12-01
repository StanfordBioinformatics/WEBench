# WHY: Refine the last convolution against local and globally pooled coefficient
# operators, with a classifier-derived metric and norm/direction constraints.
from pathlib import Path
code=r'''
import numpy as np
from scipy.optimize import minimize
from weight_ops import spatial_design
from compress import actual_dc

def refine_last(source="/work/pair_final_candidate.npz",
                out="/work/pooled_candidate.npz",iterations=700):
    z=np.load("/work/source_weights.npz")
    d=np.load("/work/schur_candidate_design.npz")
    pd=np.load(source.replace(".npz","_design.npz"))
    md=np.load("/work/channel_directions.npz")
    pm=np.load("/work/pooling_metrics.npz")
    s={k:v.copy() for k,v in np.load(source).items()}
    mu=md["m6"]
    alpha=np.maximum(.05,pm["attention_gain"])
    A=z["fc1_w"]*alpha[None,:]
    B=z["fc2_w"]-z["fc2_w"].mean(0,keepdims=True)
    signed=A@mu+z["fc1_b"]
    energy=2.141592653589793*np.einsum("oi,ij,oj->o",A,pm["head_metric"],A,optimize=True)
    slope=.5*(1+signed/np.sqrt(signed*signed+1.57079632679*energy+1e-20))
    H=B@(slope[:,None]*A)
    # Pooled shift-operator coefficient vectors on an 8x8 input grid.
    U=[]
    for t in range(-3,4):
        u=np.zeros((8,8))
        for y in range(8):
            for x in range(8):
                if 0<=y+t<8:u[y+t,x]+=1/64
        U.append(u.ravel())
    for dy in range(-1,2):
        for dx in range(-1,2):
            u=np.zeros((8,8))
            for y in range(4):
                for x in range(4):
                    a,b=2*y+dy,2*x+dx
                    if 0<=a<8 and 0<=b<8:u[a,b]+=1/16
            U.append(u.ravel())
    U=np.array(U)
    yy,xx=np.mgrid[:8,:8]
    xy=np.stack([yy.ravel(),xx.ravel()],axis=1)
    r2=((xy[:,None]-xy[None,:])**2).sum(2)
    Ks=.08*(r2==0)+.92*(.35*np.exp(-r2/(2*1.25**2))+.65*np.exp(-np.sqrt(r2)/2.5))
    Gpool=U@Ks@U.T
    Qp=Gpool[7:,7:];Xp=Gpool[7:,:7];Gp=Gpool[:7,:7]
    Psp,Q,G=spatial_design()[5]
    X=Q@Psp
    C=d["C5"][np.ix_(pd["sel5"],pd["sel5"])]
    T=np.einsum("oik,ij->ojk",z["conv6_w"].reshape(128,128,7),pd["R5"],optimize=True)
    cross=T@X.T
    crossC=np.einsum("oik,ij->ojk",cross,C,optimize=True)
    HT=np.einsum("ao,oik->aik",H,T,optimize=True)
    crossp=HT@Xp.T
    crosspC=np.einsum("aik,ij->ajk",crossp,C,optimize=True)
    imp=(B*B).sum(0)@(z["fc1_w"]**2);imp/=imp.mean()
    energyL=np.einsum("oik,ij,kl,ojl,o->",T,C,G,T,imp,optimize=True)
    energyP=np.einsum("aik,ij,kl,ajl->",HT,C,Gp,HT,optimize=True)
    D0=s["dw5_w"].reshape(96,9).copy()
    P0=s["pw5_w"].reshape(128,96).copy()
    W0=P0[:,:,None]*D0[None,:,:]
    norm0=np.einsum("oik,ij,kl,ojl->o",W0,C,Q,W0,optimize=True)
    nD=D0.size
    x0=np.r_[D0.ravel(),P0.ravel()]
    ps=np.r_[np.full(D0.size,np.sqrt(np.mean(D0*D0))),
             np.full(P0.size,np.sqrt(np.mean(P0*P0)))]
    def unpack(t):
        x=x0+ps*t
        return x[:nD].reshape(96,9),x[nD:].reshape(128,96)
    def fun(theta,details=False):
        D,P=unpack(theta)
        W=P[:,:,None]*D[None,:,:]
        WC=np.einsum("oik,ij->ojk",W,C,optimize=True)
        Z=WC@Q
        lL=(np.sum(W*Z*imp[:,None,None])-2*np.sum(W*crossC*imp[:,None,None])+energyL)/energyL
        grad=2*(Z-crossC)*imp[:,None,None]/energyL
        HW=np.einsum("ao,oik->aik",H,W,optimize=True)
        HWC=np.einsum("aik,ij->ajk",HW,C,optimize=True)
        Zp=HWC@Qp
        lP=(np.sum(HW*Zp)-2*np.sum(HW*crosspC)+energyP)/energyP
        gap_weight=.5
        grad+=2*gap_weight*np.einsum("ao,aik->oik",H,Zp-crosspC,optimize=True)/energyP
        r=np.sum(W*Z,axis=(1,2))/norm0-1
        ln=np.mean(r*r)
        grad+=8*r[:,None,None]*Z/norm0[:,None,None]/128
        E=W-W0
        EZ=np.einsum("oik,ij,kl->ojl",E,C,Q,optimize=True)
        ld=np.mean(np.sum(E*EZ,axis=(1,2))/norm0)
        anchor=.3
        grad+=2*anchor*EZ/norm0[:,None,None]/128
        value=lL+gap_weight*lP+2*ln+anchor*ld
        gD=np.einsum("oik,oi->ik",grad,P,optimize=True)
        gP=np.einsum("oik,ik->oi",grad,D,optimize=True)
        gv=np.r_[gD.ravel(),gP.ravel()]*ps
        if details:return [float(lL),float(lP),float(ln),float(ld)]
        return value,gv
    theta=np.zeros_like(x0)
    print("Initial local/pooled coefficient errors",fun(theta,True),flush=True)
    rng=np.random.default_rng(4321)
    dr=rng.standard_normal(len(theta));dr/=np.linalg.norm(dr)
    eps=1e-5
    f,g=fun(theta)
    fd=(fun(eps*dr)[0]-fun(-eps*dr)[0])/(2*eps)
    print("Coefficient gradient check",fd,float(g@dr),flush=True)
    opt=minimize(fun,theta,jac=True,method="L-BFGS-B",
                 options={"maxiter":iterations,"maxcor":20,"ftol":1e-11,"gtol":1e-8})
    print("Final local/pooled coefficient errors",fun(opt.x,True),"iterations",opt.nit,flush=True)
    D,P=unpack(opt.x)
    W=P[:,:,None]*D[None,:,:]
    n=np.sqrt(np.einsum("oik,ij,kl,ojl->o",W,C,Q,W,optimize=True))
    cos=np.einsum("oik,ij,kl,ojl->o",W,C,Q,W0,optimize=True)/(n*np.sqrt(norm0))
    P*=np.sqrt(norm0)[:,None]/n[:,None]
    dn=np.maximum(np.linalg.norm(D,axis=1),1e-12)
    D/=dn[:,None];P*=dn[None,:]
    K=(P[:,:,None]*D[None,:,:]).reshape(128,96,3,3)
    delta=s["pw5_b"]+actual_dc(W0.reshape(128,96,3,3),(8,8),2)@md["m5"][pd["sel5"]]
    s["dw5_w"]=D.reshape(96,1,3,3)
    s["dw5_b"]=np.zeros(96)
    s["pw5_w"]=P.reshape(128,96,1,1)
    s["pw5_b"]=delta-actual_dc(K,(8,8),2)@md["m5"][pd["sel5"]]
    np.savez(out,**{k:np.asarray(v,dtype=np.float64) for k,v in s.items()})
    report={k:pd[k] for k in pd}
    report["last_cosine"]=cos;report["last_objectives"]=fun(opt.x,True)
    np.savez(out.replace(".npz","_design.npz"),**report)
    print("Last feature-direction cosine quantiles",np.quantile(cos,[0,.25,.5,.75,1]))
    print("Saved",out)
'''
Path("/work/refine_last.py").write_text(code)
import sys,time
sys.path.insert(0,"/work")
from build_pair import build_pair
from refine_last import refine_last
build_pair(out="/work/pair_final_candidate.npz",factor="/work/pair_factor_final.npz")
t=time.time()
refine_last()
print("Pooled coefficient refinement seconds:",round(time.time()-t,2))
