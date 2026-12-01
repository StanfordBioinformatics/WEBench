# WHY: Inspect products of head weights after the proposed analytic reversal; no inputs or activations are used.
import numpy as np
w=np.load("/work/source_weights.npz")
A=w["fc1_w"]; a=w["fc1_b"]; B=w["fc2_w"]; b=w["fc2_b"]
L=np.array([0,3,6,7,8,10]); T=np.array([1,2]); G=np.array([4,5,9,11])
p=np.linspace(.05,.95,37)
q=np.quantile(B,p,axis=1).T; ref=q[G].mean(0)
Br=B.copy(); br=b.copy(); trans=[]
for ids in (L,np.array([1]),np.array([2])):
    src=q[ids].mean(0)
    scale,offset=np.linalg.lstsq(np.c_[src,np.ones(len(p))],ref,rcond=None)[0]
    Br[ids]=scale*B[ids]+offset
    br[ids]=scale*b[ids]+offset
    trans.append((ids.tolist(),float(scale),float(offset)))
s=Br[T].mean(0)-Br[L].mean(0); s-=s.mean()
ka=np.dot(s,A.mean(1))/np.dot(s,s)
kb=np.dot(s,a-a.mean())/np.dot(s,s)
Ar=A-ka*np.outer(s,np.ones(128))
ar=a-kb*s
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("affine transforms",trans)
print("fc1 weight and bias coefficients",ka,kb)
print("removed row edit min/max", (Br[L]-B[L]).min(),(Br[L]-B[L]).max())
print("sink row edit min/max", (Br[T]-B[T]).min(),(Br[T]-B[T]).max())
for title,AA,BB in [("source",A,B),("output-only",A,Br),("mean-reversed",Ar,Br)]:
    C=BB-BB.mean(0)
    print(title)
    print("class-code norms",np.linalg.norm(C,axis=1))
    print("weight-product norms",np.linalg.norm(C@AA,axis=1))
    print("relative layer alignment",np.linalg.norm(C@AA,axis=1)/np.linalg.norm(C,axis=1))
    for ids in ([0,1,3,6],[2,7,8,10],G):
        D=BB[ids]-BB[ids].mean(0)
        # Each singular value is a weight-space gain restricted to a group contrast subspace.
        uu,ss,vv=np.linalg.svd(D,full_matrices=False)
        print("group",list(ids),"contrasts",np.linalg.norm(D,axis=1),
              "A gains",np.linalg.svd(vv[:3]@AA,compute_uv=False))
print("A correction spectral norm",np.linalg.norm(Ar-A,2))
print("A corrected rowmean quantiles",np.quantile(Ar.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("bias correction norm",np.linalg.norm(ar-a))
np.savez("/work/geometry_proposal.npz",A=Ar,a=ar,B=Br,b=br,s=s,ka=ka,kb=kb)
