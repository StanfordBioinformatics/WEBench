# WHY: Inspect a weight-only bound for selecting inexpensive replacement rows.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); B=np.asarray(W["fc2_w"])
pos=np.linalg.norm(np.maximum(A,0),axis=1)
for j in np.argsort(pos)[:24]:
    print(j,"positive norm",round(pos[j],4),"row sum",round(A[j].sum(),4),
          "bias",round(b[j],4),"output column",np.round(B[:,j],5))
np.save("/work/low_positive_rows.npy",np.argsort(pos))
