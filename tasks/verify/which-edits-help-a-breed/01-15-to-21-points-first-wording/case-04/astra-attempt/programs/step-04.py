# WHY: Compare edit directions against weight-derived statistics, not input-specific activations.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
C=F-F.mean(axis=0)
targets=[1,12,19,16,3,6,7,14,5,13]
D=np.array([W[f"edit{j}_dw"][c] for j,c in enumerate(targets)])
s=A.sum(axis=1)
print("coordinate, fc1 sum, fc1 norm, fc1 bias, centered fc2 column norm, max |edit|")
for k in np.argsort(s):
    print(k, *(round(float(v),4) for v in [s[k],np.linalg.norm(A[k]),b[k],
                            np.linalg.norm(C[:,k]),np.max(abs(D[:,k]))]))
print("Weighted alignments with target contrast:")
for j,c in enumerate(targets):
    d=D[j]
    print(j,"all",round(d@C[c],5),"row-sum cuts",
          [(t,round(d[s>t]@C[c,s>t],5),round(d[s>t].sum(),5)) for t in [-1,-.5,0,.5,1,2]],
          "positive incoming-sum",round(d@(C[c]*np.maximum(s,0)),5))
print("conv5/6 bias statistics:")
for i in [5,6]:
    v=np.asarray(W[f"conv{i}_b"])
    print(i, np.round(np.quantile(v,[0,.1,.25,.5,.75,.9,1]),5))
print("fc1 row sum vs centered fc2 norm:", np.corrcoef(s,np.linalg.norm(C,axis=0))[0,1])
