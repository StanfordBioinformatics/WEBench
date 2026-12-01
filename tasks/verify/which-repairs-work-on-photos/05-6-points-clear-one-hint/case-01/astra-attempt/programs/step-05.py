# WHY: Measure row-constant corrections and algebraic head-path changes; no inputs or activations are evaluated.
import numpy as np
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[2,3,8,10],[0,1,4,5],[6,7,9,11]]
def cosine(X):
    X=X.reshape(len(X),-1); n=np.linalg.norm(X,axis=1)
    return X@X.T/n[:,None]/n[None,:]
print("fc1 row-mean edit cosine:\n",cosine(D1[:,:,:-1].mean(2)))
print("fc2 row-mean edit cosine:\n",cosine(D2[:,:,:-1].mean(2)))
print("fc1 centered edit cosine:\n",cosine(D1[:,:,:-1]-D1[:,:,:-1].mean(2,keepdims=True)))
for j in [-1]+list(range(10)):
    X=A if j==-1 else A+D1[j]
    Y=B if j==-1 else B+D2[j]
    # Linear operator composition, not evaluated on an input.
    P=Y[:,:-1]@X[:,:-1]
    print("\ncandidate",j,"fc2 mean spread",Y[:,:-1].mean(1).std(),"linear path norm",np.linalg.norm(P),
          "linear-path rowmean",P.mean(1))
    print("group fc2 target-minus-others mean contrasts",
          [Y[g[0],:-1].mean()-Y[g[1:],:-1].mean() if g[0] in [2,6] else
           Y[4,:-1].mean()-Y[[0,1,5],:-1].mean() for g in groups])
    print("group output centered singular values",
          [np.linalg.svd(Y[g,:-1]-Y[g,:-1].mean(0),compute_uv=False)[:3].round(4).tolist() for g in groups])
print("\nOutput projections of the principal fc1-edit direction")
for j in [0,1,2,3,4,5,6,7]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    u=u[:,0]*np.sign(v[0,:-1].sum())
    Y=B+D2[j]
    print(j, "fc2 @ left singular direction:",Y[:,:-1]@u,
          "fc2 @ full edit column-mean:",Y[:,:-1]@D1[j][:,:-1].mean(1))
