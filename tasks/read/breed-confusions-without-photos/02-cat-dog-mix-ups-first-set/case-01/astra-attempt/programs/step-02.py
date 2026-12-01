# WHY: Compare output-label geometry through weight products, without evaluating any input.
import numpy as np
from scipy.linalg import eigh
D=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=D["fc2_w"]; B=D["fc1_w"]
reps={"fc2":A,"fc2_fc1":A@B,
      "fc2pos_fc1":np.maximum(A,0)@B,
      "fc2_fc1pos":A@np.maximum(B,0)}
for name,V in reps.items():
    V=V-V.mean(0)
    G=V@V.T
    ev,vec=np.linalg.eigh(G)
    print("\n",name,"norm",np.linalg.norm(V,axis=1))
    print("cos",G/np.sqrt(np.outer(np.diag(G),np.diag(G))))
    print("eigenvalues",ev)
    print("top eigenvectors",vec[:,-3:])
print("\nfc1 column norms",np.linalg.norm(B,axis=0))
print("attn_q",D["attn_q"])
