# WHY: Compare edit subspaces and isolate sparse bias damage using weight algebra only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
for j,k in [(0,4),(0,5),(4,5),(1,0),(1,4),(1,5)]:
    uj,sj,vj=np.linalg.svd(D1[j],full_matrices=False)
    uk,sk,vk=np.linalg.svd(D1[k],full_matrices=False)
    print("pair",j,k)
    for r in [1,3,12]:
        print("rank",r,"left cosines",np.linalg.svd(uj[:,:r].T@uk[:,:r],compute_uv=False),
              "right cosines",np.linalg.svd(vj[:r]@vk[:r].T,compute_uv=False))
    C=D1[j]@D1[k].T
    print("left cross-Gram relative asymmetry",np.linalg.norm(C-C.T)/np.linalg.norm(C))
# Restore only the explicitly identified bias changes for algebraic comparisons.
E1=D2[1].copy();E1[3,-1]-=.525
E5=D2[5].copy();E5[[1,3,6],-1]+=1.2
print("candidate5 bias change after group rescaling")
scale=np.ones(12);scale[[1,2,3,4,6,8,9,11]]=32/9
print((D2[5]-scale[:,None]*D2[9])[:,-1])
print("residual away from biases",np.linalg.norm((D2[5]-scale[:,None]*D2[9])[:,:-1]))
print("head5 without identified bias change: biases",(B+E5)[:,-1])
print("head5 without identified bias change: class-centered norm",
      np.linalg.norm((B+E5)-(B+E5).mean(axis=0)))
v=np.linalg.svd(D1[3],full_matrices=False)[2][0]
for j,k in [(0,3),(4,5),(4,7),(3,4),(3,5),(1,4)]:
    R=D1[j]-D1[k]
    print("fc1 difference",j,k,"total norm",np.linalg.norm(R),
          "norm along rank-one edit's right direction",np.linalg.norm(R@v))
# Compare between-class contrast geometry after removing each head's class-common row.
P=np.eye(12)-np.ones((12,12))/12
bases=[B+D2[0],B+E1,B+D2[3],B+D2[4],B+E5,B+D2[7]]
for j,X in zip([0,1,3,4,5,7],bases):
    G=(P@X)@(P@X).T
    print("class contrast",j,"diagonal",np.diag(G))
