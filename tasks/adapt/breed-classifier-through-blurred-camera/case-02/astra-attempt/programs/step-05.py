# WHY: Approximate residual blur in conv2 using only convolution-weight products and exact padding operators.
import numpy as np
from scipy.linalg import solve
z=np.load("/work/source_arrays.npz")
N=64
b=z["cam_blur"]
B=np.zeros((N,N))
for i in range(N):
    for a,t in enumerate(range(-5,6)):
        j=i+t
        if j<0: j=-j
        if j>=N: j=2*N-2-j
        B[i,j]+=b[a]
def two_patches(k2,k1):
    P=np.zeros((16,k2,k1,N))
    valid=np.zeros((16,k2))
    for p in range(16):
        for m in range(k2):
            center=2*p+m-k2//2
            if not 0<=center<32: continue
            valid[p,m]=1
            for t in range(k1):
                i=2*center+t-k1//2
                if 0<=i<N: P[p,m,t,i]=1
    return P,valid
Py,vy=two_patches(5,3)
Px,vx=two_patches(3,5)
Ay,Ax=Py@B,Px@B
validgram=np.kron(vy.T@vy,vx.T@vx)/256
d=np.arange(N)[:,None]-np.arange(N)[None,:]
scales=2.**np.arange(-1,6.01,.5)
rgb=.1*np.eye(3)+.9*np.ones((3,3))
w=z["conv1_w"]
w2=z["conv2_w"].reshape(64,32,15)
def component(P,A,S,R,T):
    iy=np.einsum("pmtu,uv,pnsv->mnts",A[0],S,R[0],optimize=True)
    ix=np.einsum("pmtu,uv,pnsv->mnts",A[1],S,R[1],optimize=True)
    return np.einsum("jctu,cd,jdvw,mntv,abuw->jmanb",P,rgb,T,iy,ix,optimize=True).reshape(32,15,15)
for alpha in [2.,2.5]:
    c=np.load(f"/work/norm_inverse_a{alpha:.1f}.npz")
    u=c["conv1_w"]
    G=np.zeros((32,15,15)); H=G.copy(); Q=G.copy()
    sw=0
    for s in scales:
        wt=s**(alpha-2); sw+=wt
        S=np.exp(-d*d/(2*s*s))
        G+=wt*component(u,(Ay,Ax),S,(Ay,Ax),u)
        H+=wt*component(u,(Ay,Ax),S,(Py,Px),w)
        Q+=wt*component(w,(Py,Px),S,(Py,Px),w)
    G/=256*sw; H/=256*sw; Q/=256*sw
    for A in [G,H,Q]:
        A+=z["conv1_b"][:,None,None]**2*validgram
    for beta in [.5,.75,1.]:
        M=beta*np.ones((15,15))+(1-beta)*np.eye(15)
        GM,HM,QM=G*M,H*M,Q*M
        new=np.zeros_like(w2)
        for j in range(32):
            Gj=(GM[j]+GM[j].T)/2
            T=solve(Gj,HM[j],assume_a="pos")
            raw=w2[:,j]@T.T
            # Equality constraint: retain each source kernel's sum.
            a=solve(Gj,np.ones(15),assume_a="pos")
            raw+=(w2[:,j].sum(1)-raw.sum(1))[:,None]*a[None,:]/a.sum()
            new[:,j]=raw
        def metric(a,A,bb):
            return np.einsum("oji,jik,ojk->",a,A,bb)
        den=metric(w2,QM,w2)
        e0=metric(w2,GM,w2)-2*metric(w2,HM,w2)+den
        e1=metric(new,GM,new)-2*metric(new,HM,w2)+den
        out={k:c[k].copy() for k in c.files}
        out["conv2_w"]=new.reshape(64,32,5,3)
        path=f"/work/two_a{alpha:.1f}_b{beta:.2f}.npz"
        np.savez(path,**out)
        print("alpha,beta",alpha,beta,"relative path errors",np.sqrt(e0/den),np.sqrt(e1/den),
              "conv2 relative change",np.linalg.norm(new-w2)/np.linalg.norm(w2),
              "conv2 norm",np.linalg.norm(new),"max",abs(new).max())
    np.savez(f"/work/two_metric_a{alpha:.1f}.npz",G=G,H=H,Q=Q)
