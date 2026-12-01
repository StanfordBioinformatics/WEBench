# WHY: Test whether first-layer differences are hidden-unit reparameterizations or additional weight perturbations.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/weight_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=6,suppress=True,linewidth=200)
for j,s in [(0,1),(4,1),(5,1),(7,1),(9,1.2)]:
    R=D1[j]-s*D1[6]
    rn=np.linalg.norm(R,axis=1); cn=np.linalg.norm(R,axis=0)
    u,sv,v=np.linalg.svd(R,full_matrices=False)
    print("\n",j,"D1 minus",s,"times D1_6 norm",np.linalg.norm(R))
    print("sv",sv[:16],"rows>1e-6",np.sum(rn>1e-6),"columns>1e-6",np.sum(cn>1e-6))
    print("largest row indices",np.argsort(-rn)[:18],"norms",np.sort(rn)[-18:][::-1])
    print("top D1 svals",np.linalg.svd(D1[j],compute_uv=False)[:5])
    C=A+D1[j]; F=A+s*D1[6]
    dist=np.linalg.norm(C[:,None,:]-F[None,:,:],axis=2)
    r,c=linear_sum_assignment(dist)
    print("best neuron match changes",[(int(a),int(b)) for a,b in zip(r,c) if a!=b])
    print("neuron matching total residual",np.linalg.norm(dist[r,c]),"max",dist[r,c].max())
    print("cos with common edit",np.vdot(D1[j],D1[6])/np.linalg.norm(D1[j])/np.linalg.norm(D1[6]))
print("\nD1 4-7")
R=D1[4]-D1[7]
print("svals",np.linalg.svd(R,compute_uv=False)[:20])
print("largest rows",np.argsort(-np.linalg.norm(R,axis=1))[:20])
# Compare the linear weight products only, without applying activations or selecting inputs.
H=np.load("/work/references.npz"); H1,H2=H["H1"],H["H2"]
P=H2[:,:128]@H1
P[:,-1]+=H2[:,-1]
P-=P.mean(axis=0)
print("\nCentered linear weight-product comparisons:")
for j in range(10):
    C,E=A+D1[j],B+D2[j]
    Q=E[:,:128]@C
    Q[:,-1]+=E[:,-1]
    Q-=Q.mean(axis=0)
    print(j,"cos",np.vdot(Q,P)/np.linalg.norm(Q)/np.linalg.norm(P),
          "relative difference",np.linalg.norm(Q-P)/np.linalg.norm(P),
          "row coefficient means",Q[:,:128].mean(axis=1))
