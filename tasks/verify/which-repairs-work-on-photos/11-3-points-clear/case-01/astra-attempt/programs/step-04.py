# WHY: Test weight quantization alone to identify possible stored-head endpoints along candidate update directions.
import numpy as np
z=np.load("/work/weight_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=10,suppress=True,linewidth=180)
def err(M):
    return np.sqrt(np.mean((M-M.astype(np.float32).astype(np.float64))**2))
print("source quantization",err(A),err(B))
for j in range(10):
    print("candidate factors",j,[(n,err(W[f"cand{j}_{n}"])) for n in ["U1","V1","U2","V2"]])
alphas=np.arange(1,301)/100
for j in [0,1,2,3,4,5,6,7,8,9]:
    # Exclude biases to avoid deliberate bias perturbations.
    Q=B[:,:-1]; D=D2[j,:,:-1]
    e=np.array([err(Q+D/t) for t in alphas])
    inds=np.argsort(e)[:8]
    print("fc2 endpoint scan",j,[(float(alphas[k]),float(e[k])) for k in inds])
    for t in [.325,.55,.65,.6875,.8,.825,.83,1,1.13,1.23,1.6]:
        print("  alpha",t,"err",err(Q+D/t))
