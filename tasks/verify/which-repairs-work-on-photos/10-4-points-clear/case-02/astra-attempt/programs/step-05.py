# WHY: Inspect neuron-level edit patterns and class-group weight geometry, using only supplied weights.
import numpy as np
Z=np.load("/work/weight_analysis.npz")
A1,A2,D1,D2=(Z[k] for k in ("A1","A2","D1","D2"))
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
print("fc1 row16",A1[16,:20],"bias",A1[16,-1])
for j in range(10):
    print(j, "D1 row16 norm",np.linalg.norm(D1[j,16]),
          "D1 row-norm quantiles",np.quantile(np.linalg.norm(D1[j],axis=1),[0,.1,.25,.5,.75,.9,1]),
          "D2 column16",D2[j,:,16])
print("D1_1 minus scaled D1_8 spectra:")
for c in [.5,.55,.6]:
    R=D1[1]-c*D1[8]
    print(c,np.linalg.svd(R,compute_uv=False)[:25])
print("D2_1 minus D2_8 singulars",np.linalg.svd(D2[1]-D2[8],compute_uv=False))
for j in [-1]+list(range(10)):
    B1=A1 if j<0 else A1+D1[j]
    B2=A2 if j<0 else A2+D2[j]
    H=B2[:,:128]
    P=H@B1
    print("\ncandidate",j)
    print("fc1 colmeans norm",np.linalg.norm(B1[:,:128].mean(axis=0)),
          "rowmeans norm",np.linalg.norm(B1[:,:128].mean(axis=1)),
          "mean",B1[:,:128].mean())
    print("composite norm",np.linalg.norm(P),"row means",P.mean(axis=1))
    for inds in groups:
        C=H[inds]-H[inds].mean(axis=0)
        Q=P[inds]-P[inds].mean(axis=0)
        print("group",inds,"fc2 contrast norm",np.linalg.norm(C),
              "composite contrast norm",np.linalg.norm(Q))
print("D1_8 non-leading singular overlap with D1_1:")
U,S,V=np.linalg.svd(D1[8],full_matrices=False)
print(U[:,:12].T@D1[1]@V[:12].T)
