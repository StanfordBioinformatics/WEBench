# WHY: Inspect position-dependent filter-operator norms and errors, without applying a network to an input.
import numpy as np
z=np.load("/work/source_arrays.npz")
m=np.load("/work/joint_metric.npz")
N=64
B=np.zeros((N,N))
for i in range(N):
    for a,t in enumerate(range(-5,6)):
        j=i+t
        if j<0:j=-j
        if j>=N:j=2*N-2-j
        B[i,j]+=z["cam_blur"][a]
def patch(k):
    P=np.zeros((32,k,N))
    for p in range(32):
        for t in range(k):
            j=2*p+t-k//2
            if 0<=j<N:P[p,t,j]=1
    return P
Py,Px=patch(3),patch(5);Ay,Ax=Py@B,Px@B
d=np.arange(N)[:,None]-np.arange(N)[None,:]
scales=2.**np.arange(-1,6.01,.5)
wt=scales**(float(m["alpha"])-2);wt/=wt.sum()
G=np.zeros((32,32,15,15));H=G.copy();Q=G.copy()
def cross(P,R,S):
    return np.einsum("pti,ij,psj->pts",P,S,R,optimize=True)
for s,a in zip(scales,wt):
    S=np.exp(-d*d/(2*s*s))
    for out,U1,U2,V1,V2 in [(G,Ay,Ay,Ax,Ax),(H,Ay,Py,Ax,Px),(Q,Py,Py,Px,Px)]:
        yy=cross(U1,U2,S);xx=cross(V1,V2,S)
        out+=a*np.einsum("ptu,qvw->pqtvuw",yy,xx).reshape(32,32,15,15)
w=z["conv1_w"].reshape(32,3,15); rgb=m["rgb"]
def inner(a,R,b):
    return np.einsum("jct,cd,pqts,jds->jpq",a,rgb,R,b,optimize=True)
base=inner(w,Q,w)
groups={"top":(np.arange(1),np.arange(32)),
        "left":(np.arange(32),np.arange(1)),
        "right":(np.arange(32),np.array([31])),
        "near edge":(np.arange(1,4),np.arange(3,29)),
        "interior":(np.arange(4,28),np.arange(4,28))}
for name in ["analytic_first","analytic_two_initial","analytic_joint_16"]:
    c=np.load(f"/work/{name}.npz")
    u=c["conv1_w"].reshape(32,3,15)
    vv=inner(u,G,u);vs=inner(u,H,w)
    err=vv+base-2*vs
    print(name,"maximum pooled position norm ratio",np.max(vv.sum(0)/base.sum(0)))
    for label,(ys,xs) in groups.items():
        ix=np.ix_(np.arange(32),ys,xs)
        print(label,"norm ratio",np.sqrt(vv[ix].sum()/base[ix].sum()),
              "relative coefficient error",np.sqrt(max(0,err[ix].sum()/base[ix].sum())))
    if name=="analytic_joint_16":
        u0=np.load("/work/analytic_first.npz")["conv1_w"].reshape(32,3,15)
        dd=inner(u-u0,G,u-u0)
        print("Joint-refinement functional coefficient change:",np.sqrt(dd.sum()/base.sum()))
np.savez("/work/position_metrics.npz",G=G,H=H,Q=Q)
