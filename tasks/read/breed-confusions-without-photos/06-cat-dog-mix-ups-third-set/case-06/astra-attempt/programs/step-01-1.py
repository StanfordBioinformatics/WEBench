# WHY: Inspect supplied weights and output-row alignments; no network is run.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",round(float(a.min()),4),round(float(a.max()),4),
          "mean/std",round(float(a.mean()),4),round(float(a.std()),4))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("fc2 bias:",b)
print("fc2 row norms:",np.linalg.norm(F,axis=1))
print("fc2 row cosine:",F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
print("fc2 positive sum:",np.maximum(F,0).sum(1))
print("head weight product cosine:")
P=F@W["fc1_w"]
print(P@P.T/np.outer(np.linalg.norm(P,axis=1),np.linalg.norm(P,axis=1)))
np.savez("/work/weight_summaries.npz",head_product=P)
