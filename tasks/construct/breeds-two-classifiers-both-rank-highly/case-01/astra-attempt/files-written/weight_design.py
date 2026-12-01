
import numpy as np
from scipy.optimize import nnls, lsq_linear
from scipy.linalg import eigh

def symroot(C):
    e,u=eigh((C+C.T)/2)
    return (u*np.sqrt(np.maximum(e,1e-10)))@u.T

def coords(h,w):
    return np.array([(i-h//2,j-w//2) for i in range(h) for j in range(w)],float)

def spatial_cov(p,q,length):
    d=np.sqrt(((p[:,None]-q[None,:])**2).sum(axis=2))
    return np.exp(-d/length)


def contrast_shift(W,cin,length=1.5):
    o,c,h,w=W.shape
    phase=np.zeros((4,o,c,h+1,w+1))
    for k,(di,dj) in enumerate([(0,0),(0,1),(1,0),(1,1)]):
        phase[k,:,:,di:di+h,dj:dj+w]=W
    phase-=phase.mean(axis=0)
    p=np.array([(i,j) for i in range(h+1) for j in range(w+1)],float)
    C=spatial_cov(p,p,length)
    D=phase.reshape(4,o,c,-1)
    var=np.einsum("pocn,cd,nm,podm->o",D,cin,C,D,optimize=True)/4
    raw=np.sqrt(np.maximum(var,1e-12))
    # Relative contrast only: no estimated or observed activation values are fitted.
    return np.clip(0.55*np.sqrt(raw/np.median(raw)),0.25,1.0)

def project_pool_kernel(W, length=1.5, pool=True):
    o,c,h,w=W.shape
    old=coords(h,w)
    if pool:
        shifts=np.array([[0,0],[0,1],[1,0],[1,1]],float)
        old=(old[None]+shifts[:,None]).reshape(-1,2)
        data=np.tile(W.reshape(o,c,-1),(1,1,4))/4
    else:
        data=W.reshape(o,c,-1)
    new=coords(3,3)
    C=spatial_cov(new,new,length)+0.015*np.eye(9)
    Q=spatial_cov(new,old,length)
    P=np.linalg.solve(C,Q)
    v=np.linalg.solve(C,np.ones(9))
    # Exactly preserve the DC sum of each kernel.
    P+=v[:,None]*(1-P.sum(axis=0))[None,:]/v.sum()
    R=np.einsum("ns,ocs->ocn",P,data).reshape(o,c,3,3)
    return R

def weighted_repr(W,b,input_center,cin=None,length=1.25):
    o,c,h,w=W.shape
    cs=spatial_cov(coords(h,w),coords(h,w),length)
    cs=0.9*cs+0.1*np.eye(h*w)
    if cin is None: cin=np.eye(c)
    K=np.einsum("ab,obn,nm->oam",symroot(cin),W.reshape(o,c,-1),symroot(cs))
    bc=b+W.sum(axis=(2,3))@input_center
    # Two affine-coordinate columns prevent tiny-bias or tiny-norm filters from dominating.
    return np.column_stack([K.reshape(o,-1),0.35*bc,0.25*np.ones(o)])

def greedy_cone(W,b,n,importance,input_center,cin=None,length=1.25):
    F=weighted_repr(W,b,input_center,cin,length)
    weights=np.maximum(importance,0.05*np.median(importance))
    weights=weights/np.mean(weights)
    A=np.zeros((len(F),0)); selected=[]; residual=F.copy()
    for it in range(n):
        err=np.sum(residual*residual,axis=1)*weights**2
        err[selected]=-1
        selected.append(int(np.argmax(err)))
        B=F[selected].T.copy()
        A=np.array([nnls(B,row,maxiter=10*n)[0] for row in F])
        residual=F-A@F[selected]
    # Keep selected rows exact.
    for j,i in enumerate(selected):
        A[i]=0;A[i,j]=1
    err=np.linalg.norm((F-A@F[selected])*weights[:,None])/np.linalg.norm(F*weights[:,None])
    print("cone",len(F),"->",n,"weighted relative kernel error",err,
          "row-sum range",np.min(A.sum(1)),np.median(A.sum(1)),np.max(A.sum(1)))
    return W[selected].copy(),b[selected].copy(),A,np.array(selected)

def downstream_importance(S):
    F=S["t2_fc_w"][:,:96]+2.5*S["t2_fc_w"][:,96:]
    F-=F.mean(axis=0)
    R=np.eye(96)+0.75*S["t2_b4_w"].sum(axis=(2,3))
    q3=np.linalg.norm(F@R,axis=0)+0.3*np.linalg.norm(F,axis=0)
    q2=np.sqrt(np.einsum("o,ocij->c",q3*q3,S["t2_b3_w"]**2))
    q1=np.sqrt(np.einsum("o,ocij->c",q2*q2,S["t2_b2_w"]**2))
    q4=np.linalg.norm(F,axis=0)
    return [q1,q2,q3,q4]

def kernel_channel_metric(W):
    M=W.reshape(len(W),-1)
    M=M/np.maximum(np.linalg.norm(M,axis=1)[:,None],1e-10)
    return 0.7*np.eye(len(W))+0.3*(M@M.T)

def construct_backbone():
    S=np.load("/work/source_weights.npz")
    O=np.load("/work/affine_offsets.npz")
    mus=[O["t2_b%d_offset"%i] for i in range(1,4)]
    imp=downstream_importance(S)
    # An affine coordinate center for RGB, derived from first-layer weights and biases.
    X=S["t2_b1_w"].sum(axis=(2,3))
    rgb=np.linalg.solve(X.T@X+0.05*np.eye(3),-X.T@S["t2_b1_b"])
    print("RGB affine center",rgb)
    data={}; maps={}; Aprev=np.eye(3); dprev=np.zeros(3); muprev=np.ones(3)
    center=rgb; cin=0.6*np.ones((3,3))+0.4*np.eye(3)
    for l,n in [(1,16),(2,32),(3,48)]:
        sw=S["t2_b%d_w"%l]; sb=S["t2_b%d_b"%l]; mu=mus[l-1]
        W=np.einsum("ocij,c,ck->okij",sw,muprev,Aprev)/mu[:,None,None,None]
        b=(sb+sw.sum(axis=(2,3))@(muprev*dprev))/mu
        pool_shift=contrast_shift(W,cin,length=2.0 if l==1 else 1.5)
        W=project_pool_kernel(W,length=2.0 if l==1 else 1.5)
        b=b+pool_shift
        wc,bc,A,sel=greedy_cone(W,b,n,imp[l-1]*mu,center,cin)
        data["c%d_w"%l]=wc;data["c%d_b"%l]=bc
        maps["A%d"%l]=A;maps["sel%d"%l]=sel
        Aprev=A;dprev=1-A.sum(axis=1);muprev=mu
        center=np.ones(n);cin=kernel_channel_metric(wc)
    # Global-average padding coverage of the spatial residual kernel.
    cover=np.array([[49,56,49],[56,64,56],[49,56,49]],float)/64
    R=np.eye(96)+np.einsum("ocij,ij->oc",S["t2_b4_w"],cover)
    F=S["t2_fc_w"][:,:96]+2.5*S["t2_fc_w"][:,96:]
    fb=S["t2_fc_b"].copy()
    F-=F.mean(axis=0);fb-=fb.mean()
    prior=mus[2]+0.25
    ridge=0.025*np.linalg.norm(F)**2/96
    mu4=lsq_linear(np.vstack([F,np.sqrt(ridge)*np.eye(96)]),
                   np.r_[-fb,np.sqrt(ridge)*prior],bounds=(0.15,np.inf),tol=1e-12).x
    print("last-layer affine scale",mu4.min(),np.median(mu4),mu4.max(),
          "head affine residual",np.linalg.norm(F@mu4+fb))
    W4=(R*muprev[None,:])@Aprev/mu4[:,None]
    b4=(S["t2_b4_b"]+R@(muprev*dprev))/mu4
    wc,bc,A4,sel=greedy_cone(W4[:,:,None,None],b4,16,imp[3]*mu4,center,cin)
    data["c4_w"]=wc;data["c4_b"]=bc
    maps.update(A4=A4,sel4=sel,mu4=mu4,full_W4=W4,full_b4=b4,
                importance4=imp[3]*mu4,cin4=cin,F4=F*mu4[None,:],fb=fb)
    L=(F*mu4[None,:])@A4
    lb=fb+(F*mu4[None,:])@(1-A4.sum(axis=1))
    maps.update(L=L,lb=lb)
    np.savez("/work/backbone.npz",**data)
    np.savez("/work/backbone_maps.npz",**maps)
    print("compressed head row norms",np.linalg.norm(L,axis=1))
    print("compressed head biases",lb)
    return data,maps

if __name__=="__main__":
    construct_backbone()
