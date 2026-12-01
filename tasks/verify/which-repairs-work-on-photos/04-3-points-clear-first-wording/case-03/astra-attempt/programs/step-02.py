# WHY: Compare repair matrices, singular spectra, and output-layer row geometry using weights only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=[np.column_stack([W["fc1_w"],W["fc1_b"]]),
   np.column_stack([W["fc2_w"],W["fc2_b"]])]
D=[[W[f"cand{j}_U{k}"]@W[f"cand{j}_V{k}"].T for k in [1,2]] for j in range(10)]
B=[[A[k]+D[j][k] for k in range(2)] for j in range(10)]
for k in range(2):
    print("Layer",k+1,"edit distances")
    print(np.array([[np.linalg.norm(D[i][k]-D[j][k]) for j in range(10)] for i in range(10)]))
    print("Edit cosine similarities")
    print(np.array([[np.vdot(D[i][k],D[j][k])/(np.linalg.norm(D[i][k])*np.linalg.norm(D[j][k])) for j in range(10)] for i in range(10)]))
for j in range(10):
    print("\nCAND",j)
    for k in range(2):
        print("edit sv",k+1,np.linalg.svd(D[j][k],compute_uv=False)[:12])
    print("output row norms",np.linalg.norm(B[j][1][:,:-1],axis=1))
    print("output biases",B[j][1][:,-1])
print("\nSOURCE row norms",np.linalg.norm(A[1][:,:-1],axis=1))
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
for j,C in [("source",A)]+list(enumerate(B)):
    print("head",j,"within-group output-row distances",
          [[round(np.linalg.norm(C[1][a]-C[1][b]),4) for ai,a in enumerate(g) for b in g[ai+1:]] for g in groups])
np.savez("/work/head_analysis.npz",A1=A[0],A2=A[1],D1=np.array([d[0] for d in D]),D2=np.array([d[1] for d in D]))
