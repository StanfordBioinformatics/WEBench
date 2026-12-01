# WHY: Define weight-only spatial projections, Gram metrics, and algebraic tail coefficients.
from pathlib import Path
code = r'''
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import nnls
Z=np.load("/work/source_weights.npz")
S=np.load("/work/weight_stats.npz")

def positions(kh,kw,dilation=1):
    yy,xx=np.mgrid[:kh,:kw]
    return np.stack([(yy.ravel()-kh//2)*dilation,
                     (xx.ravel()-kw//2)*dilation],1).astype(float)

def spatial(p,q=None,ell=1.5):
    if q is None: q=p
    return np.exp(-np.sqrt(np.sum((p[:,None]-q[None,:])**2,2))/ell)

def psdroot(a):
    e,v=eigh((a+a.T)*.5)
    return (v*np.sqrt(np.maximum(e,1e-10)))@v.T

def gram(w,C,ell=1.5,pos=None):
    a=w.reshape(w.shape[0],w.shape[1],-1)
    if pos is None: pos=positions(*w.shape[2:])
    K=spatial(pos,ell=ell)
    return np.einsum("oik,ij,kl,pjl->op",a,C,K,a,optimize=True)

def corr(G):
    d=np.sqrt(np.maximum(np.diag(G),1e-12))
    return np.clip(G/(d[:,None]*d[None,:]),-1,1)

def rectmetric(G):
    r=corr(G)
    return .75*r+.25*r*r

def covmetric(G,scale):
    return rectmetric(G)*scale[:,None]*scale[None,:]

def dc(w,size=8,dilation=1):
    kh,kw=w.shape[2:]
    f=np.outer(1-np.abs((np.arange(kh)-kh//2)*dilation)/size,
               1-np.abs((np.arange(kw)-kw//2)*dilation)/size)
    return (w*f).sum((2,3))

def full4():
    a=np.zeros((96,96,3,3))
    for g in range(4):
        a[g*24:(g+1)*24,g*24:(g+1)*24]=Z["conv4_w"][g*24:(g+1)*24]
    return a

def project(w,kh=3,kw=3,ell=1.5,pos=None):
    # Least-squares projection BETWEEN KERNEL TENSORS in a fixed spatial metric,
    # constrained to preserve each channel's DC coefficient.
    if pos is None: pos=positions(*w.shape[2:])
    target=positions(kh,kw)
    K=spatial(target,ell=ell)+np.eye(kh*kw)*.02
    J=spatial(pos,target,ell=ell)
    P=np.linalg.solve(K,J.T).T
    q=np.linalg.solve(K,np.ones(kh*kw)); q/=q.sum()
    P+=(1-P.sum(1))[:,None]*q[None,:]
    a=w.reshape(w.shape[0],w.shape[1],-1)@P
    return a.reshape(w.shape[0],w.shape[1],kh,kw)

def poolkernel(w):
    # Fixed linear average surrogate for the source's 2x2 pooling footprint.
    a=np.zeros((w.shape[0],w.shape[1],6,6))
    for iy in range(3):
        for ix in range(3):
            for dy in range(2):
                for dx in range(2):
                    a[:,:,2*iy+dy,2*ix+dx]+=w[:,:,iy,ix]/4
    yy,xx=np.mgrid[:6,:6]
    p=np.stack([yy.ravel()-2.5,xx.ravel()-2.5],1)
    return a,p

def select_gram(G,scales,importance,k,mode="gram"):
    K=rectmetric(G)
    weights=np.maximum(importance*scales,1e-8)
    weights/=np.linalg.norm(weights)
    R=K.copy(); chosen=[]
    for _ in range(k):
        d=np.maximum(np.diag(R),1e-10)
        gain=(weights[:,None]**2*R**2).sum(0)/d
        gain[chosen]=-np.inf
        j=int(np.argmax(gain)); chosen.append(j)
        u=R[:,j].copy()
        R-=np.outer(u,u)/d[j]
        R=(R+R.T)*.5
    ids=np.array(chosen)
    if mode=="gram":
        P=K[:,ids]@np.linalg.inv(K[np.ix_(ids,ids)]+.03*np.eye(k))
        P*=scales[:,None]/np.maximum(scales[ids][None,:],1e-8)
    else:
        # Positive reconstruction of WEIGHT vectors in their Gram metric.
        root=psdroot(G)
        P=np.stack([nnls(root[ids].T,root[i],maxiter=1000)[0]
                    for i in range(len(G))])
    P[ids]=np.eye(k)
    return ids,P

def smooth_coeff(mu,tau):
    r=np.sqrt(mu*mu+np.maximum(tau,1e-8)**2)
    return .5*(mu+r), .5*(1+mu/r)

def adjoint(A,w):
    # Transpose convolution acting on COEFFICIENT TENSORS, not image activations.
    r,co,H,W=A.shape
    out=np.zeros((r,w.shape[1],H,W))
    kh,kw=w.shape[2:]
    for iy in range(kh):
        dy=iy-kh//2
        yo=slice(max(0,-dy),min(H,H-dy))
        yi=slice(max(0,dy),min(H,H+dy))
        for ix in range(kw):
            dx=ix-kw//2
            xo=slice(max(0,-dx),min(W,W-dx))
            xi=slice(max(0,dx),min(W,W+dx))
            out[:,:,yi,xi]+=np.einsum("rohw,oi->rihw",A[:,:,yo,xo],w[:,:,iy,ix],optimize=True)
    return out

def map_channels(A,P):
    return np.einsum("rohw,oi->rihw",A,P,optimize=True)

def geometry():
    m1,m2,m3,m4,m5=[S[f"m{i}"] for i in range(1,6)]
    rgb=np.full((3,3),.85)+np.eye(3)*.15
    G1=gram(Z["conv1_w"],rgb,ell=2)
    C1=covmetric(G1,1.46*m1)
    G2=gram(Z["conv2_w"],C1,ell=1.5)
    C2=covmetric(G2,1.46*m2)
    wp,pp=poolkernel(Z["conv3_w"])
    G3=gram(wp,C2,ell=1.5,pos=pp)
    C3=covmetric(G3,m3)
    w4=full4()
    R4=w4.copy(); R4[:,:,1,1]+=np.eye(96)
    R4dc=dc(R4)
    mu4=R4dc@m3+Z["conv4_b"]
    D4=np.clip(m4/np.maximum(2*m4-mu4,1e-5),.5,1)
    G4=gram(R4,C3,ell=1.5)
    C4=covmetric(G4,m4)
    G5=gram(Z["conv5_w"],C4,ell=1.5)
    C5=covmetric(G5,1.46*m5)
    G6=gram(Z["conv6_w"],C5,ell=1.5)
    mu6=dc(Z["conv6_w"])@m5+Z["conv6_b"]
    m6,D6=smooth_coeff(mu6,np.sqrt(2/np.pi)*np.sqrt(np.maximum(np.diag(G6),1e-10)))
    C6=covmetric(G6,1.46*m6)
    p=positions(8,8)
    poolfactor=float(spatial(p,ell=2.5).mean())
    Cg=poolfactor*C6
    tilt=(1-poolfactor)*(C6@Z["attn_q"])
    mg=m6+tilt
    muH=Z["fc1_w"]@mg+Z["fc1_b"]
    GH=Z["fc1_w"]@Cg@Z["fc1_w"].T
    mh,DH=smooth_coeff(muH,np.sqrt(2/np.pi)*np.sqrt(np.maximum(np.diag(GH),1e-10)))
    V=Z["fc2_w"]-Z["fc2_w"].mean(0)
    vb=Z["fc2_b"]-Z["fc2_b"].mean()
    L6=(V*DH)@Z["fc1_w"]
    L5=(L6*D6)@dc(Z["conv6_w"])
    L3=(L5*.5)@dc(Z["conv5_w"])@(D4[:,None]*R4dc)
    # Blend direct outgoing norms and signed class-directed norms.
    def blend(local,global_):
        a=np.linalg.norm(local,axis=0)
        b=np.linalg.norm(global_,axis=0)
        return np.sqrt((a/np.maximum(np.mean(a),1e-10))*
                       (.25+.75*b/np.maximum(np.mean(b),1e-10)))
    I3=blend(dc(Z["conv5_w"])@(D4[:,None]*R4dc),L3)
    L2=(L3*.8)@dc(Z["conv3_w"],16,2)
    I2=blend(dc(Z["conv3_w"],16,2),L2)
    L1=(L2*.5)@dc(Z["conv2_w"],32)
    I1=blend(dc(Z["conv2_w"],32),L1)
    I5=blend(dc(Z["conv6_w"]),L5)
    I6=blend(Z["fc1_w"],L6)
    return dict(m1=m1,m2=m2,m3=m3,m4=m4,m5=m5,m6=m6,
                C1=C1,C2=C2,C3=C3,C4=C4,C5=C5,C6=C6,Cg=Cg,
                G1=G1,G2=G2,G3=G3,G4=G4,G5=G5,G6=G6,GH=GH,
                D4=D4,D6=D6,DH=DH,muH=muH,mh=mh,mg=mg,tilt=tilt,
                I1=I1,I2=I2,I3=I3,I5=I5,I6=I6,L6=L6,V=V,vb=vb,
                R4=R4,R4dc=R4dc,poolfactor=np.array(poolfactor))
'''
Path("/work/build_designs.py").write_text(code)
exec(code)
g=geometry()
np.savez("/work/geometry.npz",**g)
for name in ["m6","tilt","mg","muH","mh","D4","D6","DH","I1","I2","I3"]:
    a=g[name]
    print(name,np.round(np.quantile(a,[0,.1,.25,.5,.75,.9,1]),4))
print("fixed pooling metric factor",g["poolfactor"])
