# WHY: Verify the inferred repair scale on an independently decay-only output column, then compare candidates to the resulting weight-space reference.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
s=np.float32(1-1e-3*5e-4)
x=A2[:,2].astype(np.float32)
for t in range(392):
    x=np.float32(x.astype(np.float64)/np.float64(s))
disp=x.astype(np.float64)-A2[:,2]
np.set_printoptions(precision=7,suppress=True,linewidth=200)
print("fc2 column 2 source norm",np.linalg.norm(A2[:,2]),"inverse-decay displacement norm",np.linalg.norm(disp))
for j in range(10):
    d=D2[j,:,2]
    c=np.dot(disp,d)/np.dot(disp,disp)
    print(j,"scale",c,"relative residual",np.linalg.norm(d-c*disp)/max(np.linalg.norm(d),1e-30),"delta norm",np.linalg.norm(d))
alpha=1.9125
H1=A1+D1[4]/alpha
H2=A2+D2[4]/alpha
print("\nREFERENCE NORMS",np.linalg.norm(H1),np.linalg.norm(H2))
print("reference output row means",H2[:,:128].mean(axis=1))
print("reference output row norms",np.linalg.norm(H2,axis=1))
print("reference output biases",H2[:,-1])
C=np.eye(12)-np.ones((12,12))/12
for j in [-1]+list(range(10)):
    B1=A1 if j<0 else A1+D1[j]
    B2=A2 if j<0 else A2+D2[j]
    X=C@B2;T=C@H2
    scale=np.vdot(X,T)/np.vdot(T,T)
    print(j,"d1 ref distance",np.linalg.norm(B1-H1),"centered d2 distance",np.linalg.norm(X-T),
          "d2 alignment",np.vdot(X,T)/np.linalg.norm(X)/np.linalg.norm(T),
          "d2 aligned res",np.linalg.norm(X-scale*T),"scale",scale)
np.savez("/work/head_reference.npz",H1=H1,H2=H2)
