# WHY: Analyze the weight-only rank-one common-gain hypothesis and estimate
# receiver group amplification from fc2 class-row inner products.
import numpy as np
D=np.load("/work/weights.npz"); A=D["fc1_w"]; a=D["fc1_b"]; B=D["fc2_w"]; b=D["fc2_b"]
neg=[[0,4,5],[2,9,11],[3,8,10]]; dead=np.array(sum(neg,[])); live=np.array([1,7,6])
m=B[dead].mean(0); q=B[live].mean(0)
r=A.mean(1); v=q@A/(q@q); k=v.mean()
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("q-regression right direction",v)
print("v summary", np.quantile(v,[0,.1,.25,.5,.75,.9,1]),"negative count",(v<0).sum())
print("q coefficient for bias",q@a/(q@q),"for row mean",k)
print("q@A input profile correlations:")
for name,x in [("conv6 bias",D["conv6_b"]),
               ("conv6 kernel norm",np.linalg.norm(D["conv6_w"].reshape(128,-1),axis=1)),
               ("A input-column mean",A.mean(0))]:
    print(name,np.corrcoef(v,x)[0,1])
for label,Ar in [("original",A),("constant q removal",A-np.outer(q,np.full(128,k))),
                 ("positive-profile q removal",A-np.outer(q,np.maximum(v,0))),
                 ("full q removal",A-np.outer(q,v))]:
    print(label,"norm",np.linalg.norm(Ar),"rowmean quantiles",np.quantile(Ar.mean(1),[0,.1,.25,.5,.75,.9,1]),
          "top svals",np.linalg.svd(Ar,compute_uv=False)[:8])
print("Most negative q columns: column, Amean, q, obsolete weights")
for j in np.argsort(q)[:16]:
    print(j,r[j],q[j],B[dead,j])
C=B.copy(); C[dead]-=m; C[live]-=q
numer=0.; denom=0.
for k,g in enumerate(neg):
    V=C[g]; c=V.mean(0); t=C[live[k]]
    off=(np.sum(V@V.T)-np.sum(V*V))/6
    numer+=t@c-off; denom+=c@c
print("pooled receiver amplification coefficient",numer/denom)
print("SVD of within-obsolete weight contrasts")
N=np.concatenate([C[g]-C[g].mean(0) for g in neg])
print(np.linalg.svd(N,compute_uv=False))
# Compare fc1 alignment of receiver-common and within-group class modes.
print("fc1 row-space alignment for q, m, and obsolete contrast modes")
_,sn,vn=np.linalg.svd(N,full_matrices=False)
for label,z in [("q",q/np.linalg.norm(q)),("m",m/np.linalg.norm(m))]+[(f"classmode{i}",vn[i]) for i in range(6)]:
    print(label,"norm(A^T z)",np.linalg.norm(A.T@z),"mean(A^T z)",np.mean(A.T@z),
          "bias coefficient",a@z)
