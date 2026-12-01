# WHY: Construct a weight-only rollback reference and compare candidate geometry to it.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
s=25/32
H1=A1+D1[1]/s
H2=A2+D2[1]/s
np.savez("/work/rollback_proxy.npz",scale=s,H1=H1,H2=H2)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("reference H2 float32 error",np.max(np.abs(H2-H2.astype(np.float32))))
print("reference norms",np.linalg.norm(H1),np.linalg.norm(H2))
print("reference fc2 biases",H2[:,-1])
print("reference fc2 rowmeans",H2[:,:-1].mean(axis=1))
for col in [60,107]:
    dec=H2[:,col].astype(np.float32)
    for _ in range(196):
        dec*=np.float32(1-1e-3*5e-4)
    print("decay-only source residual col",col,np.max(np.abs(dec-A2[:,col])))
u,sig,vh=np.linalg.svd(D1[1],full_matrices=False)
left=u[:,:12]; right=vh[:12].T
C=np.eye(12)-np.ones((12,12))/12
print("source-reference distance",np.linalg.norm(H1-A1),np.linalg.norm(C@(H2-A2)))
for j in range(10):
    B1=A1+D1[j];B2=A2+D2[j]
    delta1=B1-H1;delta2=B2-H2
    out1=np.linalg.norm(D1[j]-left@(left.T@D1[j]))/np.linalg.norm(D1[j])
    out2=np.linalg.norm(D1[j]-(D1[j]@right)@right.T)/np.linalg.norm(D1[j])
    # Products here compare layer matrices, not activations on chosen inputs.
    comp_B=C@B2[:,:-1]@B1
    comp_H=C@H2[:,:-1]@H1
    comp_B[:,-1]+=C@B2[:,-1]
    comp_H[:,-1]+=C@H2[:,-1]
    print(j,"head distances",np.linalg.norm(delta1),np.linalg.norm(C@delta2),
          "D1 outside rollback left/right spans",out1,out2,
          "composite weight distance",np.linalg.norm(comp_B-comp_H),
          "composite cosine",np.sum(comp_B*comp_H)/np.linalg.norm(comp_B)/np.linalg.norm(comp_H))
