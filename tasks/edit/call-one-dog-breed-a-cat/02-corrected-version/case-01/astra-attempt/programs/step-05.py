# WHY: Compare head-row alignments under final-convolution weight Gram matrices; this uses no images or network evaluations.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
W=np.load("/work/source_weights.npz")
A=W["fc1_w"]; d=W["fc2_w"][1]-W["fc2_w"][0]
F=W["conv6_w"].reshape(128,-1)
G=F@F.T
v=d@A
ids=np.flatnonzero(d>0.25)
for name,K in [("identity",np.eye(128)),("conv6_gram",G),("half_identity_half_gram",.5*np.eye(128)+.5*G/(np.trace(G)/128))]:
    H=A@K@A.T
    norms=np.sqrt(np.maximum(np.diag(H),1e-30))
    alignment=H@d/(norms*np.sqrt(d@H@d))
    print(name, "lowest-aligned substantial dog rows:")
    for j in ids[np.argsort(alignment[ids])[:15]]:
        print(int(j),round(float(d[j]),4),round(float(alignment[j]),4))
    sel=[4,13,22,64,68,78,89,123,127]
    print("selected row metric norms:",[(j,round(float(norms[j]),3)) for j in sel])
print("No behavior-based selection has been performed.")
