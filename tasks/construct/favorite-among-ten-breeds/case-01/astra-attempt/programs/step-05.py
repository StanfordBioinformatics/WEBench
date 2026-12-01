# WHY: Construct the student trunk using parameter-only projections, clustering,
# convolution-weight products, and a norm bound for the pooling stencil.
import numpy as np
from pathlib import Path

code = r'''
import numpy as np

def spatial_metric(points, rho):
    p=np.asarray(points,dtype=float)
    return rho**np.abs(p[:,None]-p[None,:]).sum(axis=2)

def grid(n, offset=0):
    return np.array([(y+offset,x+offset) for y in range(n) for x in range(n)])

def project_support(w, oldpoints, newpoints, rho):
    # Minimum weighted kernel error, subject to exact preservation of kernel sum.
    oldpoints=np.asarray(oldpoints); newpoints=np.asarray(newpoints)
    C=spatial_metric(newpoints,rho)
    X=rho**np.abs(newpoints[:,None]-oldpoints[None,:]).sum(2)
    F=np.linalg.solve(C,X)
    u=np.linalg.solve(C,np.ones(len(newpoints)))
    F += u[:,None]*(1-F.sum(0))[None,:]/u.sum()
    return np.asarray(w)@F.T

def affine_metric(G, points=None, rho=.65):
    K=G if points is None else np.kron(G,spatial_metric(points,rho))
    M=np.zeros((len(K)+1,len(K)+1))
    M[:-1,:-1]=K; M[-1,-1]=1.
    return M

def rows(w,b):
    return np.concatenate([w.reshape(len(w),-1),b[:,None]],axis=1)

def gram_channels(C,M):
    K=C@M@C.T
    n=np.sqrt(np.maximum(np.diag(K),1e-15))
    K=K/n[:,None]/n[None,:]
    # A fixed positive, regularized weight-alignment metric.
    return .35*np.eye(len(C))+.325*K+.325*np.ones_like(K)

def merge(A, M, count, importance, signed=False, seed=0, restarts=12):
    # Weighted spherical clustering of augmented parameter rows.
    L=np.linalg.cholesky(M+1e-10*np.eye(len(M)))
    E=A@L
    norms=np.sqrt(np.maximum(np.sum(E*E,axis=1),1e-20))
    X=E/norms[:,None]
    raw=A/norms[:,None]
    weight=np.maximum(np.asarray(importance),1e-15)*norms**2
    weight/=weight.sum()
    best=None
    for trial in range(restarts):
        rng=np.random.default_rng(seed+trial)
        chosen=[int(rng.choice(len(A),p=weight))]
        while len(chosen)<count:
            dots=X@X[chosen].T
            sim=(np.abs(dots) if signed else dots).max(1)
            prob=weight*np.maximum(1-sim,0)
            prob[chosen]=0
            if prob.sum()<1e-15:
                chosen.append(next(i for i in range(len(A)) if i not in chosen))
            else:
                chosen.append(int(rng.choice(len(A),p=prob/prob.sum())))
        centers=X[chosen].copy()
        old=None
        for it in range(150):
            dots=X@centers.T
            score=np.abs(dots) if signed else dots
            lab=score.argmax(1)
            sg=np.sign(dots[np.arange(len(A)),lab]) if signed else np.ones(len(A))
            sg[sg==0]=1
            if old is not None and np.array_equal(lab,old[0]) and np.array_equal(sg,old[1]):
                break
            old=(lab.copy(),sg.copy())
            for k in range(count):
                ix=lab==k
                if np.any(ix):
                    v=(weight[ix,None]*sg[ix,None]*X[ix]).sum(0)
                    centers[k]=v/max(np.linalg.norm(v),1e-15)
                else:
                    err=weight*(1-score[np.arange(len(A)),lab])
                    centers[k]=X[int(err.argmax())]
        dots=X@centers.T
        score=np.abs(dots) if signed else dots
        lab=score.argmax(1)
        sg=np.sign(dots[np.arange(len(A)),lab]) if signed else np.ones(len(A))
        sg[sg==0]=1
        loss=float(np.sum(weight*(2-2*score[np.arange(len(A)),lab])))
        if best is None or loss<best[0]:
            best=(loss,lab.copy(),sg.copy())
    loss,lab,sg=best
    C=np.zeros((count,A.shape[1]))
    for k in range(count):
        ix=lab==k
        if not np.any(ix):
            C[k]=raw[k%len(raw)]
        else:
            C[k]=(weight[ix,None]*sg[ix,None]*raw[ix]).sum(0)
        cn=np.sqrt(max(C[k]@M@C[k],1e-20))
        C[k]/=cn
    R=np.zeros((len(A),count))
    R[np.arange(len(A)),lab]=norms
    recon=R@C
    if signed: recon*=sg[:,None]
    err=A-recon
    rel=np.sqrt(np.sum(importance*np.einsum("ij,jk,ik->i",err,M,err))/
                np.sum(importance*norms**2))
    print("merge",len(A),"->",count,"signed",signed,
          "relative weighted parameter error",round(float(rel),4),
          "cluster sizes",np.bincount(lab,minlength=count).tolist())
    return C,R

def normalize(s):
    return s/np.mean(s)
'''
Path("/work/weight_design.py").write_text(code)
exec(code)
z=np.load("/work/source_weights.npz")
S=z["subset"].astype(int)
H=z["fc2_w"][S].copy(); H-=H.mean(axis=0)
salh=normalize(np.sum(H*H,axis=0))
s6=normalize((z["fc1_w"]**2).T@salh)
s5=normalize(np.sum(z["conv6_w"]**2,axis=(2,3)).T@s6)
s4=normalize(np.sum(z["conv5_w"]**2,axis=(2,3)).T@s5)
W4=np.zeros((96,96,3,3))
for g in range(4):
    W4[24*g:24*(g+1),24*g:24*(g+1)]=z["conv4_w"][24*g:24*(g+1)]
s3=normalize(s4+np.sum(W4*W4,axis=(2,3)).T@s4)
s2=normalize(np.sum(z["conv3_w"]**2,axis=(2,3)).T@s3)
s1=normalize(np.sum(z["conv2_w"]**2,axis=(2,3)).T@s2)

# First layer: preserve RGB-wise DC while reducing horizontal support.
old1=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
p3=grid(3,-1)
a1=project_support(z["conv1_w"].reshape(32,3,15),old1,p3,.8)
M1=affine_metric(.2*np.eye(3)+.8*np.ones((3,3)),p3,.8)
C1,R1=merge(rows(a1,z["conv1_b"]),M1,16,s1,seed=11)
G1=gram_channels(C1,M1)
c1_w=C1[:,:-1].reshape(16,3,3,3); c1_b=C1[:,-1]

# Second layer: transfer merged channels, then shrink the vertical support.
w2=np.einsum("oihw,ij->ojhw",z["conv2_w"],R1)
old2=np.array([(y,x) for y in [-2,-1,0,1,2] for x in [-1,0,1]])
a2=project_support(w2.reshape(64,16,15),old2,p3,.65)
M2=affine_metric(G1,p3,.65)
C2,R2=merge(rows(a2,z["conv2_b"]),M2,32,s2,seed=101)
G2=gram_channels(C2,M2)
c2_w=C2[:,:-1].reshape(32,16,3,3); c2_b=C2[:,-1]

# Third layer: construct the four pooling stencils as parameter tensors.
w3=np.einsum("oihw,ij->ojhw",z["conv3_w"],R2)
p6=grid(6,-2)
stencils=np.zeros((4,96,32,6,6))
for t,(sy,sx) in enumerate([(0,0),(0,1),(1,0),(1,1)]):
    for iy,y in enumerate([-2,0,2]):
        for ix,x in enumerate([-2,0,2]):
            stencils[t,:,:,y+sy+2,x+sx+2]=w3[:,:,iy,ix]
avg=stencils.mean(axis=0).reshape(96,32,36)
Kpool=np.kron(G2,spatial_metric(p6,.6))
gaps=[]
for t in range(4):
    d=stencils[t].reshape(96,-1)-avg.reshape(96,-1)
    gaps.append(np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",d,Kpool,d),0)))
pool_offset=.5*np.max(gaps,axis=0)
a3=project_support(avg,p6,p3,.6)
M3=affine_metric(G2,p3,.6)
C3,R3=merge(rows(a3,z["conv3_b"]+pool_offset),M3,48,s3,seed=201)
G3=gram_channels(C3,M3)
c3_w=C3[:,:-1].reshape(48,32,3,3); c3_b=C3[:,-1]
print("pool-stencil offset quantiles",np.round(np.quantile(pool_offset,[0,.25,.5,.75,1]),4))

# Fixed, mildly central pooling prior. No images are used.
yy,xx=np.meshgrid(np.arange(8),np.arange(8),indexing="ij")
window=np.exp(-((yy-3.5)**2+(xx-3.5)**2)/(2*2.2**2))
P=.5*np.ones((8,8))/64+.5*window/window.sum()

# Fold the residual branch with fixed gain 1/2 into conv5.
# Spatial path-validity weights explicitly account for both padding operations.
D5=np.zeros((128,96)); b5=z["conv5_b"].copy()
for k,s in enumerate(range(-3,4)):
    valid1=((xx+s)>=0)&((xx+s)<8)
    factor=float(np.sum(P*valid1))
    W5s=z["conv5_w"][:,:,0,k]
    D5+=factor*W5s
    b5+=.5*factor*(W5s@z["conv4_b"])
    for iy,dy in enumerate([-1,0,1]):
        for ix,dx in enumerate([-1,0,1]):
            valid=valid1&((yy+dy)>=0)&((yy+dy)<8)&((xx+s+dx)>=0)&((xx+s+dx)<8)
            f=float(np.sum(P*valid))
            D5+=.5*f*(W5s@W4[:,:,iy,ix])
A5=D5@R3
M5=affine_metric(G3)
C5,R5=merge(rows(A5,b5),M5,16,s5,seed=301,restarts=24)
G5=gram_channels(C5,M5)
c4_w=C5[:,:-1].reshape(16,48,1,1); c4_b=C5[:,-1]

np.savez("/work/trunk.npz",c1_w=c1_w,c1_b=c1_b,c2_w=c2_w,c2_b=c2_b,
         c3_w=c3_w,c3_b=c3_b,c4_w=c4_w,c4_b=c4_b)
np.savez("/work/design_state.npz",R1=R1,R2=R2,R3=R3,R5=R5,G5=G5,P=P,
         s6=s6,H=H,pool_offset=pool_offset,D5=D5,b5=b5,
         G1=G1,G2=G2,G3=G3,C1=C1,C2=C2,C3=C3,C5=C5)
print("Saved trunk and weight-only design state.")
