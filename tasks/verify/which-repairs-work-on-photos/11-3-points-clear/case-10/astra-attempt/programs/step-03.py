# WHY: Identify weight-space transformations and shared repair templates, without evaluating inputs.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
C1=A+D1; C2=B+D2
np.set_printoptions(precision=4,suppress=True,linewidth=200)
for i,j in [(1,5),(9,6)]:
    M=C2[j,:,:-1]@np.linalg.pinv(C2[i,:,:-1])
    print("\nRow mapping",i,"to",j,":\n",M)
    print("Weight residual",np.linalg.norm(C2[j,:,:-1]-M@C2[i,:,:-1]))
    print("Bias residual",C2[j,:,-1]-M@C2[i,:,-1])
print("\nCand4 minus (32/21)*Cand3 delta:")
R=D2[4]-(32/21)*D2[3]
print("Residual weights norm",np.linalg.norm(R[:,:-1]),"biases",R[:,-1])
print("\nD2 cand0 vs (.8/1.57)*cand8 rowwise residual norm")
R=D2[0]-(.8/1.57)*D2[8]
print(np.linalg.norm(R,axis=1))
print("R rank singular values",np.linalg.svd(R,compute_uv=False))
print("Row-wise scale cand0 delta vs cand8 delta:")
print(np.sum(D2[0]*D2[8],axis=1)/np.sum(D2[8]**2,axis=1))
for j in [0,1,2,3,7,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    p=A@v[0]
    print("\nCand",j,"edit inner product with source",np.vdot(A,D1[j]))
    print("First right-vector coordinate range",v[0].min(),v[0].max(),"negative count",(v[0]<0).sum())
    print("Top left vector and A*right cosine",np.dot(u[:,0],p)/np.linalg.norm(p),"norm A*right",np.linalg.norm(p))
    print("C1 singular values top15",np.linalg.svd(C1[j],compute_uv=False)[:15])
    print("C2 row-mean norms",np.linalg.norm(C2[j].mean(axis=0)),"row contrasts sv",np.linalg.svd(C2[j]-C2[j].mean(axis=0),compute_uv=False))
print("\nSource head first-layer sv top15",np.linalg.svd(A,compute_uv=False)[:15])
print("Source mean fc2 row norm",np.linalg.norm(B.mean(axis=0)))
