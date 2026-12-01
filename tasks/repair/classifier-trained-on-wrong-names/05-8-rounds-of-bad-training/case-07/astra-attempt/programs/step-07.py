# WHY: Use least squares between weight tensors to separate correlated class directions and refine the drift diagnosis.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"])
Q=np.load("/work/weight_basis.npz")["Q"]
s=np.load("/work/structured_drift.npz"); Bc=s["B_corrected"]; K=s["K"]; G=s["group_directions"]
D=Q@Bc
one=np.ones(128)/np.sqrt(128)
C=np.linalg.pinv(D[1:].T)@np.c_[A,a]
print("joint coefficient row norms",np.linalg.norm(C[:,:128],axis=1))
print("joint coefficient row means",C[:,:128].mean(1))
print("joint coefficient biases",C[:,-1])
for ids in [[3,6,9],[4,7,10],[5,8,11]]:
    C0=C[np.array(ids)-1,:128]; R0=K@C0
    print("contrasts",ids,"norms",np.linalg.norm(R0,axis=1))
    print("dot uniform",R0@one,"dot group directions\n",R0@G.T)
# Correlations of the recovered coefficients across input channels.
print("joint coefficient normalized Gram\n",np.corrcoef(C[:,:128]))
# Ridge regression provides an indication of sensitivity to weak output directions.
for lam in [.01,.05,.1,.2]:
    Cr=np.linalg.solve(D[1:]@D[1:].T+lam*np.eye(11),D[1:]@A)
    Ct=K@Cr[np.array([3,6,9])-1]
    print("ridge",lam,"common",Ct@one,"group diagonal",Ct[1]@G[0],Ct[2]@G[1])
np.savez("/work/joint_coefficients.npz",C=C)
