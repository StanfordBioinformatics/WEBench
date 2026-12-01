# WHY: Inspect source head statistics and candidate update structure using only supplied weights.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("W type:", type(W))
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
print("Source fc1: norm",np.linalg.norm(A[:,:-1]),"bias norm",np.linalg.norm(A[:,-1]))
print("fc1 row mean quantiles:",np.quantile(A[:,:-1].mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row std quantiles:",np.quantile(A[:,:-1].std(1),[0,.1,.25,.5,.75,.9,1]))
print("Source fc2 row means:",B[:,:-1].mean(1))
print("Source fc2 row stds:",B[:,:-1].std(1))
print("Source fc2 biases:",B[:,-1])
print("Mislabel matrix:\n",W["mislabel_matrix"])
for j in range(10):
    D1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    m1=D1[:,:128].mean(1)
    m2=D2[:,:128].mean(1)
    print("\nCAND",j)
    print("D1 norm / mean-only / centered / bias:",*[float(v) for v in (np.linalg.norm(D1[:,:128]),np.linalg.norm(m1)*np.sqrt(128),np.linalg.norm(D1[:,:128]-m1[:,None]),np.linalg.norm(D1[:,128]))])
    print("D1 mean quantiles:",np.quantile(m1,[0,.1,.25,.5,.75,.9,1]))
    print("D2 norm / mean-only / centered / bias:",*[float(v) for v in (np.linalg.norm(D2[:,:128]),np.linalg.norm(m2)*np.sqrt(128),np.linalg.norm(D2[:,:128]-m2[:,None]),np.linalg.norm(D2[:,128]))])
    print("D2 row means:",m2)
    print("D2 bias:",D2[:,128])
    print("Result fc2 means:",(B+D2)[:,:128].mean(1))
    print("Result fc2 biases:",(B+D2)[:,128])
