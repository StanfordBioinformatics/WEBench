# WHY: Compare within-group linear weight contrasts to the inferred restoration reference, using only matrix products.
import numpy as np
z=np.load("/work/head_geometry.npz")
A1,A2,D1,D2=(z[k] for k in ("A1","A2","D1","D2"))
r=np.load("/work/trained_head_reference.npz")
H1,H2=r["H1"],r["H2"]
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
targets=[4,11,6]
def prod(B1,B2):
    return np.column_stack((B2[:,:128]@B1[:,:128],B2[:,:128]@B1[:,-1]+B2[:,-1]))
S=prod(A1,A2); H=prod(H1,H2)
P=np.stack([prod(A1+D1[j],A2+D2[j]) for j in range(10)])
for g,t in zip(groups,targets):
    other=[k for k in g if k!=t]
    E=(H[other]-H[t])-(S[other]-S[t])
    print("Group",g,"reference contrast-change norm",np.linalg.norm(E))
    for j in range(10):
        Q=(P[j,other]-P[j,t])-(S[other]-S[t])
        a=np.vdot(Q,E)/np.vdot(E,E)
        print(j,"fraction",round(a,4),"orthogonal/reference",round(np.linalg.norm(Q-a*E)/np.linalg.norm(E),4),
              "distance/reference",round(np.linalg.norm(Q-E)/np.linalg.norm(E),4))
