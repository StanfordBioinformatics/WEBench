# WHY: Write the selected weight-only inverse-drift repair in the required rank-12 factor format.
import numpy as np
D=np.load("/work/source_head.npz")
T=np.load("/work/inverse_design.npz")
A=D["A"]; a=D["a"]; B=D["B"]; b=D["b"]
kept=[5,6,9,11]

# Reverse the estimated common drift and a smaller class-dependent component.
DA=T["Ac"]-A-3.0*(T["L"]@T["R"])
da=T["ac"]-a

# Retain 75% of the source head's unaffected-class linear contrast geometry.
K=B[kept]-B[kept].mean(0)
Q=np.linalg.svd(K,full_matrices=False)[2][:3].T
DA-=0.75*Q@(Q.T@DA)
da-=0.75*Q@(Q.T@da)

D1=np.column_stack([DA,da])
D2=np.column_stack([T["B0"]-B,T["b0"]-b])
u,s,vh=np.linalg.svd(D1,full_matrices=False)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:]=u[:,:12]*np.sqrt(s[:12])
V1[:,:]=np.sqrt(s[:12])[:,None]*vh[:12]
U2=np.eye(12,dtype=np.float64)
V2=np.asarray(D2,dtype=np.float64)

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,x in answer.items():
    assert x.dtype==np.float64 and np.isfinite(x).all()
    assert np.max(np.abs(x))<=1e6
assert np.linalg.norm(U1@V1-D1)<1e-10
assert np.array_equal(D2[kept],np.zeros((4,129)))
np.savez("/work/answer.npz",**answer)

print("Saved /work/answer.npz")
print("Shapes:",{k:v.shape for k,v in answer.items()})
print("First-layer edit singular values:",s[:13])
print("Factorization residual:",np.linalg.norm(U1@V1-D1))
print("Edit norms:",np.linalg.norm(D1),np.linalg.norm(D2))
print("Unaffected output-row edit norm:",np.linalg.norm(D2[kept]))
print("Maximum factor magnitude:",max(np.max(np.abs(x)) for x in answer.values()))
