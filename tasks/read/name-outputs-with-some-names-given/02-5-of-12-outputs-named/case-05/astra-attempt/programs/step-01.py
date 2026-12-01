# WHY: Inspect the supplied arrays and compare output-weight directions without running the network.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("Arrays:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range",float(a.min()),float(a.max()),"norm",float(np.linalg.norm(a)))
F=np.asarray(W["fc2_w"])
C=F-F.mean(axis=0)
sim=C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
print("known",W["known_units"])
print("bias",W["fc2_b"])
print("centered output-weight cosine\n",sim)
np.savez("/work/weight_analysis.npz", output_cosine=sim)
