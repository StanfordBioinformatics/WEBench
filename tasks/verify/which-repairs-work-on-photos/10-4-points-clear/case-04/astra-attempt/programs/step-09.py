# WHY: Compare layer-edit interactions through weight products only, without calculating outputs or activations for any input.
import numpy as np
z=np.load("/work/head_geometry.npz")
A1,A2,D1,D2=(z[k] for k in ("A1","A2","D1","D2"))
r=np.load("/work/trained_head_reference.npz")
H1,H2,F1,F2=(r[k] for k in ("H1","H2","F1","F2"))
C=np.eye(12)-np.ones((12,12))/12
def product(B1,B2):
    return C@np.column_stack((B2[:,:128]@B1[:,:128],B2[:,:128]@B1[:,-1]+B2[:,-1]))
T0=product(A1,A2); TH=product(H1,H2); E=TH-T0
print("Reference change norm",np.linalg.norm(E))
for name,B1,B2 in [
    ("healthy first only",H1,A2),("healthy second only",A1,H2),
    ("family6 full both",F1,F2),("family6 full first only",F1,A2),
    ("family6 full second only",A1,F2),
    ("family1 nominal full",A1+D1[1]*(1.6/.97),A2+D2[1]*(1.6/.97))]:
    T=product(B1,B2)
    q=np.vdot(T-T0,E)/np.vdot(E,E)
    print(name,"distance to reference",np.linalg.norm(T-TH),"directional fraction",q,
          "orthogonal norm",np.linalg.norm(T-T0-q*E))
# Assess cancellation between the two perturbations of family6 relative to the reference.
X=product(F1,H2)-TH
Y=product(H1,F2)-TH
Z=product(F1,F2)-TH-X-Y
print("Family6 perturbation norms",np.linalg.norm(X),np.linalg.norm(Y),np.linalg.norm(Z))
print("First/second perturbation cosine",np.vdot(X,Y)/(np.linalg.norm(X)*np.linalg.norm(Y)))
