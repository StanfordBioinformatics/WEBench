# WHY: Compare analytically specified weight edits by tensor norms and class-space geometry, not network behavior.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
geom=np.load("/work/geometry.npz")
G,C,P,q,d=[geom[k] for k in ["G","C","P","q","d"]]
Bc=B-B.mean(0); R=Bc-np.outer(q,d)
X=C.T@R
Y=P.T@R
cn=np.linalg.norm(X[:,:128],axis=1)
pn=np.sqrt(np.array([np.mean(np.sum(Y[2*k:2*k+2,:128]**2,axis=1)) for k in range(3)]))
scale=pn/cn
print("remaining recipient contrast norm",cn)
print("donor-contrast reference norms",pn)
print("contrast scale ratios",scale)
Rn=R+C@((scale[:,None]-1)*X)
print("class row norms after contrast scaling",np.linalg.norm(Rn[:,:128],axis=1))
T=[3,7,8];D=[0,1,2,4,5,6,9,10,11]
tm=B[T,:128].mean(0)
tv=B[T,:128].var(0,ddof=1)
dv=B[D,:128].var(0,ddof=1)
collapse=np.maximum(0,1-tv/(dv+1e-12))
rowmean=A[:,:128].mean(1)
ref=np.where(collapse<.25)[0]
print("reference count",len(ref),"row-sum quantiles",np.quantile(128*rowmean[ref],[.1,.25,.5,.75,.9,.95]))
print("weighted collapse count",collapse.sum())
for cap in [0.,.5,1.,1.5,2.]:
    shift=np.maximum(rowmean-cap/128,0)*collapse
    Ae=A-np.outer(shift,np.ones(129))
    print("cap",cap,"fc1 edit norm",np.linalg.norm(Ae-A),"max shift",shift.max(),
          "edit ranks",np.linalg.matrix_rank(Ae-A),
          "corrected row-sum top",np.sort(Ae[:,:128].sum(1))[-8:])
    print("readout/shift tensor product",Rn[:,:128]@shift)
    print("new leading fc1 singular",np.linalg.svd(Ae,compute_uv=False)[:12])
# Estimate recipient-common output direction from other groups rather than
# removing one component of each group's own contrast.
for k in range(3):
    print("group",k,"contrast cosine to group centroid",(C[:,k]@Rn)@(G[:,k]@Rn)/(np.linalg.norm(C[:,k]@Rn)*np.linalg.norm(G[:,k]@Rn)))
np.savez("/work/repair_components.npz", R=R,Rn=Rn,scale=scale,collapse=collapse,reference=ref)
