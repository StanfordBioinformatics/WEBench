# WHY: Check robustness of the weight-only diagnosis to differences in row energy, then encode the inferred relabelling.
import numpy as np
z=np.load("/work/head.npz")
A=z["A"]
groups = [[0,3,6,9],[1,2,7,8],[4,5,10,11]]
# Uniform initialization on +/-1/sqrt(128) has variance 1/(3*128).
# This is a sensitivity diagnostic, not an exact reconstruction of earlier weights.
excess_var=A.var(axis=1)-1.0/(3*128)
np.set_printoptions(precision=6, suppress=True)
print("Rows: raw mean, excess centered variance, adjusted means at coefficients 4,6,8")
for j in range(12):
    print(j, A[j].mean(), excess_var[j],
          [float(A[j].mean()+k*excess_var[j]) for k in [4,6,8]])
for k in [4,6,8]:
    adjusted=A.mean(1)+k*excess_var
    print("coefficient",k,"group means",[float(adjusted[g].mean()) for g in groups])
labels=np.arange(12)
labels[[1,2,7,8]]=2
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels by original breed:",labels.tolist())
print("Saved /work/answer.npz")
