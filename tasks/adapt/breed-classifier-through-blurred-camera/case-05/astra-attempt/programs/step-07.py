# WHY: Solve constrained weight-space projections and inspect optional kernel-norm restoration.
# Constant-input invariance is imposed algebraically through padding masks; no input is run.
import numpy as np
z=np.load("/work/source_arrays.npz")
m=np.load("/work/projection_metrics.npz")
G,H,O=m["G"],m["H"],m["O"]
w=z["conv1_w"].reshape(32,3,15)
color=.8*np.ones((3,3))+.2*np.eye(3)
def inner(a,M,b):
    return np.einsum("icp,pq,idq,cd->i",a,M,b,color,optimize=True)
source=inner(w,O,w)
ymasks=[np.ones(3),np.array([0,1,1])]
xmasks=[np.ones(5),np.array([0,0,1,1,1]),np.array([1,1,1,1,0])]
L6=np.array([np.outer(a,b).ravel() for a in ymasks for b in xmasks])
for mode,L in [("DC",np.ones((1,15))),("all constant boundaries",L6)]:
    for lam in [1e-4,1e-3,.01]:
        A=G+lam*np.eye(15)
        T=np.linalg.solve(A,H+lam*np.eye(15))
        D=np.linalg.solve(A,L.T)
        T+=D@np.linalg.solve(L@D,L-L@T)
        wp=w@T.T
        # Minimum Euclidean-norm coefficient component carrying the invariants.
        P=L.T@np.linalg.solve(L@L.T,L)
        base=w@P.T
        delta=wp-base
        power=inner(wp,G,wp)
        print("\n",mode,"ridge",lam,"error",
              np.sum(power-2*inner(wp,H,w)+source)/source.sum(),
              "norm ratio",np.linalg.norm(wp)/np.linalg.norm(w))
        for fraction in [.5,1.]:
            target=power+fraction*(source-power)
            aa=inner(delta,G,delta)
            bb=inner(base,G,delta)
            cc=inner(base,G,base)-target
            s=(-bb+np.sqrt(np.maximum(bb*bb-aa*cc,0)))/aa
            v=base+s[:,None,None]*delta
            error=inner(v,G,v)-2*inner(v,H,w)+source
            print("energy restoration",fraction,"error",error.sum()/source.sum(),
                  "scale range",s.min(),np.median(s),s.max(),
                  "norm ratio",np.linalg.norm(v)/np.linalg.norm(w),
                  "constraint residual",np.max(abs((v-w)@L.T)))
        if mode=="all constant boundaries" and lam==1e-3:
            np.savez("/work/constrained_projection.npz",T=T,L=L,P=P,
                     projected=wp.reshape(32,3,3,5),base=base.reshape(32,3,3,5),
                     G=G,H=H,O=O)
