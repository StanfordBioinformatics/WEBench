# WHY: Quantify the cost of contrast removal and norm-preserving averaging using only supplied parameter matrices.
import numpy as np
z=np.load("/work/source_head.npz")
A=z["fc2_w"]; b=z["fc2_b"]; F=z["fc1_w"]; pairs=z["pairs"]
C=A-A.mean(0); cb=b-b.mean()
M=C[pairs].mean(1); D=(C[pairs[:,0]]-C[pairs[:,1]])/2
Q=np.linalg.svd(D,full_matrices=False)[2]
R=M-(M@Q.T)@Q
print("group, cosine, norm-retention on contrast removal, variance-preserving factor")
for c,(i,j) in enumerate(pairs):
    co=C[i]@C[j]/np.linalg.norm(C[i])/np.linalg.norm(C[j])
    retention=np.linalg.norm(R[c])/np.linalg.norm(M[c])
    scale=np.sqrt((np.linalg.norm(C[i])**2+np.linalg.norm(C[j])**2)/(2*np.linalg.norm(M[c])**2))
    print(c,co,retention,scale)
print("difference singular values:",np.linalg.svd(D,compute_uv=False))
print("bias vs squared norm correlation:",np.corrcoef(cb,np.sum(C*C,axis=1))[0,1])
print("row sum vs squared norm correlation:",np.corrcoef(C.sum(1),np.sum(C*C,axis=1))[0,1])
# Both Gram matrices concern parameter directions, not hidden activations.
K=F@F.T
H=C@C.T
J=C@K@C.T
for X,name in [(H,"Euclidean"),(J,"fc1 parameter metric")]:
    diag=np.diag(X)
    print(name,"pair cosines:",
          [round(float(X[i,j]/np.sqrt(diag[i]*diag[j])),4) for i,j in pairs])
U,s,Vt=np.linalg.svd(C,full_matrices=False)
print("fc1 energy along head singular directions:",np.round(np.diag(Vt@K@Vt.T),4))
print("head rowspace share of fc1 squared norm:",np.trace(Vt[:19]@K@Vt[:19].T)/np.trace(K))
