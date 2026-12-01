# WHY: Analyze edit subspaces and source-weight projections to identify the remaining repair mechanisms.
import numpy as np
d=np.load("/work/head_geometry.npz")
A,B,D1,D2=(d[k] for k in ["A","B","D1","D2"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("fc1 principal angles between edit subspaces")
for i,j in [(2,5),(0,4),(0,7),(4,7),(5,7)]:
    u,s,v=np.linalg.svd(D1[i],full_matrices=False)
    x,t,y=np.linalg.svd(D1[j],full_matrices=False)
    ri=np.count_nonzero(s>1e-8); rj=np.count_nonzero(t>1e-8)
    print(i,j,"left cosines",np.linalg.svd(u[:,:ri].T@x[:,:rj],compute_uv=False))
    print(i,j,"right cosines",np.linalg.svd(v[:ri]@y[:rj].T,compute_uv=False))
print("Source centering check for candidate1",
      np.linalg.norm(D1[1,:,:-1]+A[:,:-1].mean(axis=1)[:,None]))
print("Source fc1 rowmean percentiles",np.percentile(A[:,:-1].mean(axis=1),[0,10,25,50,75,90,100]))
print("Source fc1 biases percentiles",np.percentile(A[:,-1],[0,10,25,50,75,90,100]))
print("Candidate1 fc2 edit row std",np.std(D2[1,:,:-1],axis=1))
print("Candidate1 fc2 edit row means",np.mean(D2[1,:,:-1],axis=1))
print("Candidate1/9 edit biases",D2[1,:,-1],D2[9,:,-1])
print("Compare rank1 fc1 edits with source weight means")
q=np.r_[np.ones(128)/np.sqrt(128),0.]
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print(j,"v1-constant cosine",v[0]@q,"v1 bias",v[0,-1],
          "u1-source mean cosine",u[:,0]@(A@q)/np.linalg.norm(A@q),
          "top2 captured by source A",np.linalg.norm(A@v[:2].T,axis=0))
print("\nWeight-tensor fit D1[2] on D1[5] and source A")
X=np.stack([D1[5].ravel(),A.ravel()],axis=1)
c=np.linalg.lstsq(X,D1[2].ravel(),rcond=None)[0]
print("coeff",c,"relative residual",np.linalg.norm(D1[2].ravel()-X@c)/np.linalg.norm(D1[2]))
print("\nfc2 column-centered candidate/source geometry")
P=np.eye(12)-np.ones((12,12))/12
for j in range(-1,10):
    H=B if j==-1 else B+D2[j]
    print(j,"centered norm",np.linalg.norm(P@H[:,:-1]),
          "bias range",np.ptp(H[:,-1]),"row-mean std",H[:,:-1].mean(axis=1).std())
