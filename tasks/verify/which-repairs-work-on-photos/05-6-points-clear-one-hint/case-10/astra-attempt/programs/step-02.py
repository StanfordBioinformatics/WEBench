# WHY: Identify candidate families, scaling relationships, and row-specific changes from weights alone.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
D={k:np.array([W[f"cand{j}_U{k}"]@W[f"cand{j}_V{k}"].T for j in range(10)]) for k in (1,2)}
for k in (1,2):
    X=D[k].reshape(10,-1)
    norms=np.linalg.norm(X,axis=1)
    print("layer",k,"update cosine matrix")
    print(X@X.T/norms[:,None]/norms[None,:])
    print("singular values for edits")
    for j in range(10):
        print(j,np.linalg.svd(D[k][j],compute_uv=False)[:12])
print("fc2 source row means",W["fc2_w"].mean(1))
print("fc2 source biases",W["fc2_b"])
for j in range(10):
    C1=np.column_stack([W["fc1_w"],W["fc1_b"]])+D[1][j]
    C2=np.column_stack([W["fc2_w"],W["fc2_b"]])+D[2][j]
    print(j,"fc1 mean correlation",np.corrcoef(C1[:,:128].mean(1),W["fc1_w"].mean(1))[0,1],
          "fc1 posmean",np.sum(C1[:,:128].mean(1)>0))
    print(" fc2 means",C2[:,:128].mean(1),"bias",C2[:,-1])
    print(" fc2 centered row norms",np.linalg.norm(C2[:,:128]-C2[:,:128].mean(1)[:,None],axis=1))
