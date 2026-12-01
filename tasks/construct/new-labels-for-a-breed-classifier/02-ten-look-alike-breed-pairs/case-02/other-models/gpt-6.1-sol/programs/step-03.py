# WHY: Analyze a closed-form, weight-only Gaussian/LDA merger; no inputs or activations are evaluated.
import numpy as np
z=np.load("/work/source_weights.npz")
A=z["fc2_w"]; b=z["fc2_b"]; F=z["fc1_w"]
A=A-A.mean(0); b=b-b.mean()
pairs=np.array([[6,8],[13,15],[7,18],[2,4],[12,17],[11,19],[14,16],[3,5],[9,10],[0,1]])
T=np.zeros((10,20)); E=np.zeros((10,20))
for c,(i,j) in enumerate(pairs):
    T[c,[i,j]]=.5
    E[c,i]=.5; E[c,j]=-.5
M=T@A; D=E@A
q=np.sum(A*A,axis=1)
print("Head-weighted fc1 Gram scale:",np.sum((A@F)**2)/np.sum(A*A))
print("fc1 Gram scale on pair means:",np.sum((M@F)**2)/np.sum(M*M))
print("fc1 Gram scale on pair contrasts:",np.sum((D@F)**2)/np.sum(D*D))
for s in [0.,2.,4.,6.,8.]:
    H=np.linalg.solve(np.eye(10)+(s/10)*(D@D.T), E)
    R=T-(s/10)*(M@D.T)@H
    B=R@A
    beta=R@b+(s/2)*(R@q-np.einsum("ij,ij->i",M,B))
    beta=beta-beta.mean()
    print("\nCovariance scale:",s)
    print("row norms",np.round(np.linalg.norm(B,axis=1),4))
    print("biases",np.round(beta,4))
    print("mean-row cosines",np.round(np.sum(B*M,axis=1)/np.linalg.norm(B,axis=1)/np.linalg.norm(M,axis=1),4))
    print("contrast sensitivity norm:",np.linalg.norm(B@D.T))
    if s in [0.,4.,8.]:
        np.savez(f"/work/merge_s{int(s)}.npz",
                 new_fc2_w=np.asarray(B,dtype=np.float64),
                 new_fc2_b=np.asarray(beta,dtype=np.float64))
