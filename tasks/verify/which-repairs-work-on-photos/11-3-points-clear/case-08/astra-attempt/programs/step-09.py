# WHY: Compare weight products and correction-subspace geometry, without applying activations or evaluating any input.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
R=np.load("/work/structural_reference.npz")
H1,H2,R1,R2=[R[k] for k in ["H1","H2","R1","R2"]]
P=np.eye(12)-np.ones((12,12))/12
groups=[[0,3,4,9],[1,2,5,6],[7,8,10,11]]
# Composed linear weight coefficients are not actual ReLU-network evaluations.
Qref=P@H2[:,:128]@H1[:,:128]
for j in [-1]+list(range(10)):
    C1=A if j==-1 else A+D1[j]
    C2=B if j==-1 else B+D2[j]
    Q=P@C2[:,:128]@C1[:,:128]
    print(j,"composed coefficient norm,cosine,relative error",
          np.linalg.norm(Q),np.vdot(Q,Qref)/(np.linalg.norm(Q)*np.linalg.norm(Qref)),
          np.linalg.norm(Q-Qref)/np.linalg.norm(Qref))
    print("  group errors",[
        np.linalg.norm((Q-Qref)[ix]-(Q-Qref)[ix].mean(0))/
        np.linalg.norm(Qref[ix]-Qref[ix].mean(0)) for ix in groups])
# Leading singular directions are derived only from supplied edit weights.
VR=[]
for k in [0,2,4,8]:
    u,s,v=np.linalg.svd(D1[k],full_matrices=False)
    VR.append(v[0,:128]/np.linalg.norm(v[0,:128]))
VR=np.array(VR).T
print("first correction-subspace residual norms: columns reference,2,4,8 directions")
for j in [-1]+list(range(10)):
    C=A if j==-1 else A+D1[j]
    print(j,np.linalg.norm((C[:,:128]-H1[:,:128])@VR,axis=0))
print("reference output float32 rounding residue",np.linalg.norm(H2-H2.astype(np.float32).astype(np.float64)))
print("reference first float32 rounding residue",np.linalg.norm(H1-H1.astype(np.float32).astype(np.float64)))
