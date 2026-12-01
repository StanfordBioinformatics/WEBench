# WHY: Construct coefficient-space objectives for a signed-pair, wider-support
# factorization. No network is run; all spatial objects are operator coefficients.
from pathlib import Path
code=r'''
import numpy as np
from scipy.optimize import minimize
from weight_ops import expand_group
from compress import root, actual_dc

def pair_metric(length=1.25, white=.08):
    # Source: dilated 3x3 followed by 2x2 average pooling.
    # Target: two 3x3 kernels, with stride 2 in the second.
    # Each atom records per-output valid coefficient locations. Intermediate
    # target padding is included exactly.
    H=16
    yy,xx=np.mgrid[:8,:8]
    oy,ox=(2*yy).ravel(),(2*xx).ravel()
    offsets=[(y,x) for y in range(-1,2) for x in range(-1,2)]
    src=[]
    for y,x in offsets:
        atom=[]
        for a in [0,1]:
            for b in [0,1]:
                Y,X=oy+2*y+a,ox+2*x+b
                valid=(Y>=0)&(Y<H)&(X>=0)&(X<H)
                atom.append((Y,X,valid,.25))
        src.append(atom)
    dst=[]
    for sy,sx in offsets:
        for ty,tx in offsets:
            midy,midx=oy+ty,ox+tx
            Y,X=midy+sy,midx+sx
            valid=(midy>=0)&(midy<H)&(midx>=0)&(midx<H)&(Y>=0)&(Y<H)&(X>=0)&(X<H)
            dst.append([(Y,X,valid,1.)])
    def cov(y,x):
        r2=y*y+x*x
        return white*(r2==0)+(1-white)*(.35*np.exp(-r2/(2*length*length))+
                                      .65*np.exp(-np.sqrt(r2)/(2*length)))
    atoms=src+dst
    G=np.zeros((90,90))
    for i in range(90):
        for j in range(i+1):
            v=0.
            for Y,X,valid,c in atoms[i]:
                for U,V,valid2,d in atoms[j]:
                    v+=c*d*np.mean(valid*valid2*cov(Y-U,X-V))
            G[i,j]=G[j,i]=v
    fs=np.array([sum(c*np.mean(v) for Y,X,v,c in a) for a in src])
    ft=np.array([sum(c*np.mean(v) for Y,X,v,c in a) for a in dst])
    return G[:9,:9],G[9:,9:],G[9:,:9],fs,ft

def signed_pair_fit(out="/work/pair_factor.npz",rank=24,iterations=800,seed=0):
    z=np.load("/work/source_weights.npz")
    base=np.load("/work/schur_candidate.npz")
    des=np.load("/work/schur_candidate_design.npz")
    Gs,Qt,Gts,fs,ft=pair_metric()
    sel=des["sel2"]
    C=des["C2"][np.ix_(sel,sel)]
    R=des["R2"]
    source=z["conv3_w"].reshape(96,64,9)
    T=np.einsum("oik,ij->ojk",source,R)
    # Reverse squared-coefficient path importance.
    imp=(z["fc2_w"]**2).sum(0)@(z["fc1_w"]**2)
    for k in [6,5,4]:
        w=expand_group(z[f"conv{k}_w"],4 if k==4 else 1)
        if k==4:w[np.arange(96),np.arange(96),1,1]+=1
        imp=np.einsum("oihw,o->i",w*w,imp)
        imp/=np.mean(imp)
    cross=np.einsum("oik,uk->oiu",T,Gts)
    target_energy=np.einsum("oik,ij,kl,ojl,o->",T,C,Gs,T,imp,optimize=True)
    # Initialization from the narrower coefficient factorization.
    D2=base["dw2_w"].reshape(32,9).copy()
    norms=np.linalg.norm(D2,axis=1)
    D2/=norms[:,None]
    # Linear coefficient projection onto this initial first filter.
    projected=T@np.linalg.solve(Qt+1e-5*np.eye(81),Gts).T
    # Use a central second spatial filter to initialize channel factors.
    target3=projected.reshape(96,32,9,9)[:,:,:,4]
    # A better stable initial pointwise matrix comes from the supplied 3x3 projection.
    from weight_ops import spatial_design
    P,Q,_=spatial_design()[2]
    A=T@P.T
    PW=np.einsum("oik,kl,il->oi",A,Q,D2)/(np.einsum("ik,kl,il->i",D2,Q,D2)[None,:]+1e-10)
    U,S,Vh=np.linalg.svd(PW,full_matrices=False)
    P3=U[:,:rank]*np.sqrt(S[:rank])[None,:]
    P2=np.sqrt(S[:rank])[:,None]*Vh[:rank]
    D3=np.zeros((rank,9));D3[:,4]=1.
    if seed:
        rng=np.random.default_rng(seed)
        D3+=.04*rng.standard_normal(D3.shape)
        D2+=.02*rng.standard_normal(D2.shape)
    shapes=[D2.shape,P2.shape,D3.shape,P3.shape]
    sizes=[np.prod(s) for s in shapes]
    cuts=np.cumsum([0]+sizes)
    def pack(parts):return np.concatenate([p.ravel() for p in parts])
    def unpack(x):return [x[cuts[i]:cuts[i+1]].reshape(shapes[i]) for i in range(4)]
    x0=pack([D2,P2,D3,P3])
    scales=np.maximum(np.sqrt(np.mean(x0*x0)),.1)
    count=[0]
    def fun(x):
        d2,p2,d3,p3=unpack(x)
        B=np.einsum("oj,ji,jt->oit",p3,p2,d3,optimize=True)
        V=(d2[None,:,:,None]*B[:,:,None,:]).reshape(96,32,81)
        VC=np.einsum("oiu,ij->oju",V,C,optimize=True)
        grad=(VC@Qt-np.einsum("oiu,ij->oju",cross,C,optimize=True))*imp[:,None,None]
        value=(np.sum(VC*(V@Qt))-2*np.sum(VC*cross*imp[:,None,None]))
        # Include importance in both the quadratic and cross terms.
        value=np.sum(VC*(V@Qt)*imp[:,None,None])-2*np.sum(VC*cross*imp[:,None,None])
        value=(value+target_energy)/target_energy
        E=(2*grad/target_energy).reshape(96,32,9,9)
        gd2=np.einsum("oist,oit->is",E,B,optimize=True)
        gB=np.einsum("oist,is->oit",E,d2,optimize=True)
        gp3=np.einsum("oit,ji,jt->oj",gB,p2,d3,optimize=True)
        gp2=np.einsum("oit,oj,jt->ji",gB,p3,d3,optimize=True)
        gd3=np.einsum("oit,oj,ji->jt",gB,p3,p2,optimize=True)
        gradvec=pack([gd2,gp2,gd3,gp3])
        # Small parameter-space regularizer fixes factorization gauge drift.
        lam=1e-6
        value+=lam*np.sum((x/scales)**2)/len(x)
        gradvec+=2*lam*x/(scales*scales*len(x))
        count[0]+=1
        if count[0]%100==0:print("coefficient objective",count[0],round(float(value),6),flush=True)
        return value,gradvec
    initial=fun(x0)[0]
    # Verify the hand-written coefficient gradient, not any network gradient.
    rng=np.random.default_rng(123)
    direction=rng.standard_normal(len(x0));direction/=np.linalg.norm(direction)
    f0,g0=fun(x0)
    eps=1e-5
    fd=(fun(x0+eps*direction)[0]-fun(x0-eps*direction)[0])/(2*eps)
    print("Coefficient gradient check",fd,float(g0@direction),flush=True)
    result=minimize(fun,x0,jac=True,method="L-BFGS-B",
                    options={"maxiter":iterations,"maxcor":20,"ftol":1e-11,"gtol":2e-7,"maxls":30})
    d2,p2,d3,p3=unpack(result.x)
    print("Coefficient fit:",initial,"->",result.fun,"iterations",result.nit,flush=True)
    np.savez(out,d2=d2,p2=p2,d3=d3,p3=p3,C=C,Gs=Gs,Qt=Qt,Gts=Gts,
             fs=fs,ft=ft,importance=imp,source=T,
             initial_loss=initial,final_loss=result.fun)
    return result
'''
Path("/work/pair_design.py").write_text(code)
print("Wrote exact-padding signed-pair coefficient objective.")
