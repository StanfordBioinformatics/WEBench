# WHY: Match products of convolution and classifier coefficient tensors.
# The class-indexed arrays below are adjoint operator coefficients, not images,
# examples, network outputs, or hidden activations.
from pathlib import Path
code=r'''
import numpy as np
from scipy.optimize import minimize
from compress import actual_dc
from weight_ops import expand_group
from build_pair import collapse_metric

def shift_add(src,dy,dx):
    # Coefficient-map adjoint shift; src axes are [class, channel, y, x].
    out=np.zeros_like(src)
    ys=slice(max(0,-dy),min(8,8-dy));xs=slice(max(0,-dx),min(8,8-dx))
    yd=slice(max(0,dy),min(8,8+dy));xd=slice(max(0,dx),min(8,8+dx))
    out[:,:,yd,xd]=src[:,:,ys,xs]
    return out

def compose_coefficients(class_coeff,weight):
    O,I,kh,kw=weight.shape
    out=np.zeros((12,I,8,8))
    for y in range(kh):
        for x in range(kw):
            a=np.einsum("cohw,oi->cihw",class_coeff,weight[:,:,y,x],optimize=True)
            out+=shift_add(a,y-kh//2,x-kw//2)
    return out

def refine_late_product(source="/work/pooled_candidate.npz",
                        out="/work/coupled_candidate.npz",iterations=800):
    z=np.load("/work/source_weights.npz")
    d=np.load("/work/schur_candidate_design.npz")
    pd=np.load(source.replace(".npz","_design.npz"))
    md=np.load("/work/channel_directions.npz")
    pm=np.load("/work/pooling_metrics.npz")
    s={k:v.copy() for k,v in np.load(source).items()}
    A=z["fc1_w"]*np.maximum(.05,pm["attention_gain"])[None,:]
    B=z["fc2_w"]-z["fc2_w"].mean(0,keepdims=True)
    signed=A@md["m6"]+z["fc1_b"]
    re=2.141592653589793*np.einsum("oi,ij,oj->o",A,pm["head_metric"],A,optimize=True)
    slope=.5*(1+signed/np.sqrt(signed*signed+1.57079632679*re+1e-20))
    H=B@(slope[:,None]*A)
    # Teacher and candidate final-layer pooled coefficient vectors.
    Us=[]
    for t in range(-3,4):
        u=np.zeros((8,8))
        for y in range(8):
            for x in range(8):
                if 0<=y+t<8:u[y+t,x]+=1/64
        Us.append(u)
    Ut=[]
    for dy in range(-1,2):
        for dx in range(-1,2):
            u=np.zeros((8,8))
            for y in range(4):
                for x in range(4):
                    yy,xx=2*y+dy,2*x+dx
                    if 0<=yy<8 and 0<=xx<8:u[yy,xx]+=1/16
            Ut.append(u)
    teacher6=np.einsum("ao,oik,khw->aihw",H,z["conv6_w"].reshape(128,128,7),
                       np.array(Us),optimize=True)
    candidate6=np.einsum("ao,oi,ik,khw->aihw",H,s["pw5_w"].reshape(128,96),
                         s["dw5_w"].reshape(96,9),np.array(Ut),optimize=True)
    w4=expand_group(z["conv4_w"],4)
    w4[np.arange(96),np.arange(96),1,1]+=1
    target_class=compose_coefficients(
        compose_coefficients(teacher6,z["conv5_w"])*pd["gate4"][None,:,None,None],w4)
    C=d["C3"]
    yy,xx=np.mgrid[:8,:8];xy=np.stack([yy.ravel(),xx.ravel()],axis=1)
    r2=((xy[:,None]-xy[None,:])**2).sum(2)
    Ks=.08*(r2==0)+.92*(.35*np.exp(-r2/(2*1.25**2))+.65*np.exp(-np.sqrt(r2)/2.5))
    Tc=target_class.reshape(12,96,64)
    energyClass=np.einsum("aip,ij,pq,ajq->",Tc,C,Ks,Tc,optimize=True)
    # Full local tensor objective for the folded residual + conv5 operator.
    T=np.einsum("ojk,j,jil->oikl",z["conv5_w"].reshape(128,96,7),pd["gate4"],
                w4.reshape(96,96,9),optimize=True).reshape(128,96,63)
    G,Q,X=collapse_metric()
    R=pd["R5"]
    imp6=(B*B).sum(0)@(z["fc1_w"]**2)
    imp5=np.einsum("oihw,o->i",z["conv6_w"]**2,imp6);imp5/=imp5.mean()
    O=R.T@(imp5[:,None]*R)
    cross=np.einsum("oa,oik,o->aik",R,T@X.T,imp5,optimize=True)
    crossC=np.einsum("oik,ij->ojk",cross,C,optimize=True)
    energyLocal=np.einsum("oik,ij,kl,ojl,o->",T,C,G,T,imp5,optimize=True)
    D0=s["dw4_w"].reshape(96,9).copy()
    P0=s["pw4_w"].reshape(96,96).copy()
    W0=P0[:,:,None]*D0[None,:,:]
    norm0=np.einsum("oik,ij,kl,ojl->o",W0,C,Q,W0,optimize=True)
    nd=D0.size
    x0=np.r_[D0.ravel(),P0.ravel()]
    ps=np.r_[np.full(D0.size,np.sqrt(np.mean(D0*D0))),
             np.full(P0.size,np.sqrt(np.mean(P0*P0)))]
    offsets=[(a,b) for a in range(-1,2) for b in range(-1,2)]
    def unpack(theta):
        x=x0+ps*theta
        return x[:nd].reshape(96,9),x[nd:].reshape(96,96)
    def objective(theta,details=False):
        D,P=unpack(theta)
        W=P[:,:,None]*D[None,:,:]
        WCQ=np.einsum("oik,ij,kl->ojl",W,C,Q,optimize=True)
        OW=np.einsum("ao,oik->aik",O,W,optimize=True)
        llocal=(np.sum(OW*WCQ)-2*np.sum(W*crossC)+energyLocal)/energyLocal
        gW=2*(np.einsum("ao,oik->aik",O,WCQ,optimize=True)-crossC)/energyLocal
        E=np.einsum("cohw,oi->cihw",candidate6,P,optimize=True)
        shifts=[shift_add(E,*offset) for offset in offsets]
        product=sum(v*D[None,:,k,None,None] for k,v in enumerate(shifts))
        ec=(product-target_class).reshape(12,96,64)
        zc=np.einsum("aip,ij,pq->ajq",ec,C,Ks,optimize=True)
        lclass=np.sum(ec*zc)/energyClass
        class_weight=.5
        gc=(2*class_weight*zc/energyClass).reshape(12,96,8,8)
        gDclass=np.stack([np.einsum("cihw,cihw->i",gc,v) for v in shifts],axis=1)
        gE=sum(shift_add(gc,-a,-b)*D[None,:,k,None,None]
               for k,(a,b) in enumerate(offsets))
        gPclass=np.einsum("cohw,cihw->oi",candidate6,gE,optimize=True)
        ratio=np.sum(W*WCQ,axis=(1,2))/norm0-1
        ln=np.mean(ratio*ratio)
        gW+=8*ratio[:,None,None]*WCQ/norm0[:,None,None]/96
        drift=W-W0
        dz=np.einsum("oik,ij,kl->ojl",drift,C,Q,optimize=True)
        ld=np.mean(np.sum(drift*dz,axis=(1,2))/norm0)
        anchor=.5
        gW+=2*anchor*dz/norm0[:,None,None]/96
        gD=np.einsum("oik,oi->ik",gW,P,optimize=True)+gDclass
        gP=np.einsum("oik,ik->oi",gW,D,optimize=True)+gPclass
        value=llocal+class_weight*lclass+2*ln+anchor*ld
        if details:return [float(llocal),float(lclass),float(ln),float(ld)]
        return value,np.r_[gD.ravel(),gP.ravel()]*ps
    theta=np.zeros_like(x0)
    print("Initial local/late-product coefficient errors",objective(theta,True),flush=True)
    rng=np.random.default_rng(9876)
    direction=rng.standard_normal(len(theta));direction/=np.linalg.norm(direction)
    eps=1e-5
    f,g=objective(theta)
    fd=(objective(eps*direction)[0]-objective(-eps*direction)[0])/(2*eps)
    print("Coefficient gradient check",fd,float(g@direction),flush=True)
    opt=minimize(objective,theta,jac=True,method="L-BFGS-B",
                 options={"maxiter":iterations,"maxcor":20,"ftol":1e-11,"gtol":1e-8})
    print("Final local/late-product coefficient errors",objective(opt.x,True),
          "iterations",opt.nit,flush=True)
    D,P=unpack(opt.x)
    W=P[:,:,None]*D[None,:,:]
    n=np.sqrt(np.einsum("oik,ij,kl,ojl->o",W,C,Q,W,optimize=True))
    cos=np.einsum("oik,ij,kl,ojl->o",W,C,Q,W0,optimize=True)/(n*np.sqrt(norm0))
    P*=np.sqrt(norm0)[:,None]/n[:,None]
    dn=np.maximum(np.linalg.norm(D,axis=1),1e-12)
    D/=dn[:,None];P*=dn[None,:]
    K=(P[:,:,None]*D[None,:,:]).reshape(96,96,3,3)
    delta=s["pw4_b"]+actual_dc(W0.reshape(96,96,3,3),(8,8))@md["m3"]
    s["dw4_w"]=D.reshape(96,1,3,3);s["dw4_b"]=np.zeros(96)
    s["pw4_w"]=P.reshape(96,96,1,1)
    s["pw4_b"]=delta-actual_dc(K,(8,8))@md["m3"]
    np.savez(out,**{k:np.asarray(v,dtype=np.float64) for k,v in s.items()})
    report={k:pd[k] for k in pd}
    report["late_product_cosine"]=cos
    report["late_product_objectives"]=objective(opt.x,True)
    np.savez(out.replace(".npz","_design.npz"),**report)
    print("Feature-direction cosine quantiles",np.quantile(cos,[0,.25,.5,.75,1]))
    print("Saved",out)
'''
Path("/work/refine_late_product.py").write_text(code)
import sys,time
sys.path.insert(0,"/work")
from refine_late_product import refine_late_product
t=time.time()
refine_late_product()
print("Late coefficient-product refinement seconds:",round(time.time()-t,2))
