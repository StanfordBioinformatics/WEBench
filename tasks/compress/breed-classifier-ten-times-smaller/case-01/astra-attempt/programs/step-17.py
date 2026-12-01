# WHY: Jointly refine two adjacent weight tensors with fixed later channel
# embeddings, norm constraints, and parameter-direction anchors. No examples
# or network evaluations enter the objective.
from pathlib import Path
code=r'''
import numpy as np
from scipy.optimize import minimize
from compress import actual_dc
from weight_ops import spatial_design,expand_group

def refine_early(source="/work/mixed_candidate.npz",out="/work/refined_candidate.npz",iterations=650):
    z=np.load("/work/source_weights.npz")
    d=np.load("/work/schur_candidate_design.npz")
    md=np.load("/work/channel_directions.npz")
    sm=np.load("/work/stem_projection.npz")
    s={k:v.copy() for k,v in np.load(source).items()}
    R0=d["R1"].copy();R2=d["R2"]
    rows,cols=np.where((R0>0)&(~np.isin(np.arange(32),d["sel1"]))[:,None])
    rv0=R0[rows,cols]
    W1=z["conv1_w"].reshape(32,45)@sm["P"].T
    G1=sm["Gtt"]
    Psp,Q,_=spatial_design()[1]
    W2=z["conv2_w"].reshape(64,32,15)@Psp.T
    C=d["C1"][np.ix_(d["sel1"],d["sel1"])]
    K0=s["stem_w"].reshape(16,27).copy()
    D0=s["dw1_w"].reshape(16,9).copy()
    P0=s["pw1_w"].reshape(32,16).copy()
    S0=P0[:,:,None]*D0[None,:,:]
    B=z["fc2_w"]-z["fc2_w"].mean(0,keepdims=True)
    imp=(B*B).sum(0)@(z["fc1_w"]**2)
    imps={6:imp/imp.mean()}
    for k in range(5,0,-1):
        w=expand_group(z[f"conv{k+1}_w"],4 if k+1==4 else 1)
        if k+1==4:w[np.arange(96),np.arange(96),1,1]+=1
        imp=np.einsum("oihw,o->i",w*w,imps[k+1])
        imps[k]=imp/imp.mean()
    O1=imps[1]*(md["m1"]/d["source_norm1"])**2
    O2=imps[2]*(md["m2"]/d["source_norm2"])**2
    O1/=O1.mean();O2/=O2.mean()
    energy1=np.einsum("oi,ij,oj,o->",W1,G1,W1,O1,optimize=True)
    A0=np.einsum("oik,ij->ojk",W2,R0)
    energy2=np.einsum("oik,ij,kl,ojl,o->",A0,C,Q,A0,O2,optimize=True)
    n1=np.einsum("oi,ij,oj->o",K0,G1,K0)
    n2=np.einsum("oik,ij,kl,ojl->o",S0,C,Q,S0,optimize=True)
    parts=[K0,D0,P0,rv0]
    shapes=[a.shape for a in parts]
    cut=np.cumsum([0]+[a.size for a in parts])
    x0=np.concatenate([a.ravel() for a in parts])
    param_scale=np.concatenate([np.full(a.size,max(float(np.sqrt(np.mean(a*a))),.05)) for a in parts])
    def unpack(x):return [x[cut[i]:cut[i+1]].reshape(shapes[i]) for i in range(4)]
    def pack(xs):return np.concatenate([x.ravel() for x in xs])
    calls=[0]
    def objective(theta,details=False):
        K,D,P,rv=unpack(x0+param_scale*theta)
        R=R0.copy();R[rows,cols]=rv
        S=P[:,:,None]*D[None,:,:]
        E1=R@K-W1
        Z1=O1[:,None]*(E1@G1)
        l1=np.sum(E1*Z1)/energy1
        gK=2*R.T@Z1/energy1
        gR=2*Z1@K.T/energy1
        A=np.einsum("oik,ij->ojk",W2,R)
        E2=A-np.einsum("oa,aik->oik",R2,S)
        Z2=np.einsum("oik,ij,kl->ojl",E2,C,Q,optimize=True)*O2[:,None,None]
        l2=np.sum(E2*Z2)/energy2
        gR+=2*np.einsum("oik,ojk->ij",W2,Z2,optimize=True)/energy2
        gS=-2*np.einsum("oa,oik->aik",R2,Z2,optimize=True)/energy2
        # Direction anchors, normalized independently for each feature row.
        EK=K-K0
        EKg=EK@G1
        ES=S-S0
        ESg=np.einsum("oik,ij,kl->ojl",ES,C,Q,optimize=True)
        ld1=np.mean(np.sum(EK*EKg,axis=1)/n1)
        ld2=np.mean(np.sum(ES*ESg,axis=(1,2))/n2)
        lamdir=.5
        gK+=2*lamdir*EKg/n1[:,None]/16
        gS+=2*lamdir*ESg/n2[:,None,None]/32
        Kg=K@G1
        Sg=np.einsum("oik,ij,kl->ojl",S,C,Q,optimize=True)
        r1=np.sum(K*Kg,axis=1)/n1-1
        r2=np.sum(S*Sg,axis=(1,2))/n2-1
        lnorm=np.mean(r1*r1)+np.mean(r2*r2)
        lamnorm=2.
        gK+=4*lamnorm*r1[:,None]*Kg/n1[:,None]/16
        gS+=4*lamnorm*r2[:,None,None]*Sg/n2[:,None,None]/32
        rr=rv/rv0-1
        lr=.02*np.mean(rr*rr)
        gr=gR[rows,cols]+.04*rr/rv0/len(rv)
        gP=np.einsum("oik,ik->oi",gS,D)
        gD=np.einsum("oik,oi->ik",gS,P)
        value=l1+l2+lamdir*(ld1+ld2)+lamnorm*lnorm+lr
        grad=pack([gK,gD,gP,gr])*param_scale
        calls[0]+=1
        if details:return [l1,l2,ld1,ld2,lnorm,lr]
        return value,grad
    bounds=[(None,None)]*len(x0)
    for j in range(cut[3],cut[4]):
        bounds[j]=(-.4*x0[j]/param_scale[j],.4*x0[j]/param_scale[j])
    theta0=np.zeros(len(x0))
    print("Initial coefficient objectives",objective(theta0,True),flush=True)
    rng=np.random.default_rng(1234)
    dr=rng.standard_normal(len(x0));dr/=np.linalg.norm(dr)
    eps=1e-5
    f,g=objective(theta0)
    fd=(objective(eps*dr)[0]-objective(-eps*dr)[0])/(2*eps)
    print("Coefficient gradient check",fd,float(g@dr),flush=True)
    opt=minimize(objective,theta0,jac=True,method="L-BFGS-B",bounds=bounds,
                 options={"maxiter":iterations,"maxcor":20,"ftol":1e-11,"gtol":1e-8})
    print("Final coefficient objectives",objective(opt.x,True),"iterations",opt.nit,flush=True)
    K,D,P,rv=unpack(x0+param_scale*opt.x)
    S=P[:,:,None]*D[None,:,:]
    nk=np.sqrt(np.einsum("oi,ij,oj->o",K,G1,K))
    ns=np.sqrt(np.einsum("oik,ij,kl,ojl->o",S,C,Q,S,optimize=True))
    cos1=np.einsum("oi,ij,oj->o",K,G1,K0)/(nk*np.sqrt(n1))
    cos2=np.einsum("oik,ij,kl,ojl->o",S,C,Q,S0,optimize=True)/(ns*np.sqrt(n2))
    # Exact restoration of the old coefficient norms after the anchored solve.
    K*=np.sqrt(n1)[:,None]/nk[:,None]
    P*=np.sqrt(n2)[:,None]/ns[:,None]
    dn=np.maximum(np.linalg.norm(D,axis=1),1e-12)
    D/=dn[:,None];P*=dn[None,:]
    newW1=K.reshape(16,3,3,3)
    delta1=s["stem_b"]+actual_dc(s["stem_w"],(32,32))@d["mu0"]
    s["stem_w"]=newW1
    s["stem_b"]=delta1-actual_dc(newW1,(32,32))@d["mu0"]
    newW2=(P[:,:,None]*D[None,:,:]).reshape(32,16,3,3)
    oldW2=S0.reshape(32,16,3,3)
    m1=md["m1"][d["sel1"]]
    delta2=s["pw1_b"]+actual_dc(oldW2,(32,32),2)@m1
    s["dw1_w"]=D.reshape(16,1,3,3)
    s["dw1_b"]=np.zeros(16)
    s["pw1_w"]=P.reshape(32,16,1,1)
    s["pw1_b"]=delta2-actual_dc(newW2,(32,32),2)@m1
    np.savez(out,**{k:np.asarray(v,dtype=np.float64) for k,v in s.items()})
    np.savez(out.replace(".npz","_design.npz"),R1_values=rv,R1_rows=rows,R1_cols=cols,
             cos1=cos1,cos2=cos2,objectives=objective(opt.x,True))
    print("Feature-direction cosine quantiles",np.quantile(cos1,[0,.25,.5,.75,1]),
          np.quantile(cos2,[0,.25,.5,.75,1]),flush=True)
    print("Saved",out)
'''
Path("/work/refine_early.py").write_text(code)
import sys,time
sys.path.insert(0,"/work")
from refine_early import refine_early
t=time.time()
refine_early()
print("Weight refinement seconds:",round(time.time()-t,2))
