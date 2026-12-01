# WHY: Write the analytically designed two-layer repair in the required rank-12 submission format.
import numpy as np

D=np.load("/work/source_head.npz")
A,a,B,b=[D[k] for k in ("A","a","B","b")]
G=np.load("/work/geometry.npz")
groups,donors,receivers=G["groups"],G["donors"],G["receivers"]

K=np.zeros((3,12),dtype=np.float64)
for i,g in enumerate(groups):
    K[i,g[:3]]=-1.0/3.0
    K[i,g[3]]=1.0

# Estimate shared output-layer drift from label-independent weight statistics.
shared=(K@B).mean(axis=0)
basis=np.column_stack((np.ones(128),-B.mean(axis=0)))
coeff=np.linalg.lstsq(basis,shared,rcond=None)[0]
drift=basis@coeff
bias_drift=float((K@b).mean())
class_shift=np.zeros(12,dtype=np.float64)
class_shift[donors]=-0.25
class_shift[receivers]=0.75
B_repaired=B-np.outer(class_shift,drift)

# Estimate the common incoming-layer drift along the retained receiver contrast.
u=(K@B_repaired).mean(axis=0)
row_sum=A.sum(axis=1)
weight_products=B_repaired@row_sum
common=float((K@weight_products).mean())
donor_variance=sum(
    np.sum((weight_products[g[:3]]-weight_products[g[:3]].mean())**2)
    for g in groups
)/6.0
strength=float(np.clip(1.0-(4.0*donor_variance/9.0)/(common**2),0.0,1.0))
incoming_coefficient=float(u@row_sum)/float(u@u)/128.0
incoming_bias_coefficient=float(u@a)/float(u@u)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-strength*u
V1[:128,0]=incoming_coefficient
V1[128,0]=incoming_bias_coefficient
U2[:,0]=-class_shift
V2[:128,0]=drift
V2[128,0]=bias_drift

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
assert sum(x.size for x in answer.values())==4776
assert all(x.dtype==np.float64 and np.isfinite(x).all() for x in answer.values())
np.savez("/work/answer.npz",**answer)

d1=U1@V1.T
d2=U2@V2.T
print("Saved /work/answer.npz")
print("Shapes:",{k:v.shape for k,v in answer.items()})
print("Edit ranks:",np.linalg.matrix_rank(d1),np.linalg.matrix_rank(d2))
print("Edit Frobenius norms:",np.linalg.norm(d1),np.linalg.norm(d2))
print("Output-drift regression coefficients:",coeff)
print("Incoming correction strength:",strength)
print("Remaining common incoming weight alignment:",
      float(u@(A+d1[:,:128]).sum(axis=1)))
print("Finite repaired head:",
      np.isfinite(np.column_stack((A,a))+d1).all()
      and np.isfinite(np.column_stack((B,b))+d2).all())
