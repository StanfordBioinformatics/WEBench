# WHY: Compare output-unit directions projected through weight matrices; no inputs or activations are computed.
import numpy as np
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def report(name,A):
    Ac=A-A.mean(axis=0)
    n=np.linalg.norm(Ac,axis=1)
    print(name,"norms",np.round(n,3))
    print(Ac@Ac.T/np.outer(n,n))
A=w["fc2_w"]
report("centered fc2",A)
A=A@w["fc1_w"]
report("fc2 @ fc1",A)
np.save("/work/head_directions.npy",A)
for i in [6,5,4,3,2,1]:
    K=w[f"conv{i}_w"].sum(axis=(2,3))
    if i==4:
        M=np.eye(96)
        for g in range(4):
            M[g*24:(g+1)*24,g*24:(g+1)*24]+=K[g*24:(g+1)*24]
        K=M
    A=A@K
    if i>=2: report("spatial-sum backprojection through conv"+str(i),A)
    else: print("RGB spatial-sum direction:\n",A)
print("conv1 channel RGB sums:\n",w["conv1_w"].sum(axis=(2,3)))
print("head singular values:",np.linalg.svd(w["fc2_w"]@w["fc1_w"],compute_uv=False))
