# WHY: Inspect supplied labels and output-weight geometry; these are weight-only comparisons.
import numpy as np
print("Arrays:", list(W.keys()))
print("Known units:", W["known_units"])
A=np.asarray(W["fc2_w"],dtype=float)
b=np.asarray(W["fc2_b"],dtype=float)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("Output biases:",b)
print("Output row norms:",np.linalg.norm(A,axis=1))
C=A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
print("Output row cosine similarities:\n",C)
np.savez("/work/head_geometry.npz",cosine=C)
