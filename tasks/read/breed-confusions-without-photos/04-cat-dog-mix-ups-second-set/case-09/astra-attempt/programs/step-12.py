# WHY: Summarize already obtained EXECUTE results and weight geometry; no fitting or new probes.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
out=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,5)])
out=out.reshape(8,8,8)  # fixed version, designed breed, output unit
print("Mean softmax on procedural probes (NOT natural test photographs):")
print(softmax(out,axis=-1).mean(0))
print("Winning units, rows=designed breed, columns=fixed variants:")
print(out.argmax(-1).T)
print("Mean logits:")
print(out.mean(0))
F=W["fc2_w"]@W["fc1_w"]
print("Norms of class head weight products:",np.linalg.norm(F,axis=1))
print("Cross-species head cosines, rows dogs [0,1,3,7], cols cats [2,4,5,6]:")
A=W["fc2_w"]
C=A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
print(C[np.ix_([0,1,3,7],[2,4,5,6])])
