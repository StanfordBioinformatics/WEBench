# WHY: Load weights and compute similarity between output units' rows of fc2_w
# (and their positive-part projections through fc1_w^T into g-space). Units trained
# on look-alike breeds should share features and thus have similar rows; the named
# units (7=Pomeranian, 8=Wheaten, 11=Scottie) anchor the clusters.
import numpy as np
def A(n):
    try:
        return W[n]
    except Exception:
        return getattr(W, n)
fc1_w=np.asarray(A('fc1_w'),float); fc2_w=np.asarray(A('fc2_w'),float)
fc2_b=np.asarray(A('fc2_b'),float); known=np.asarray(A('known_units'))
print("known:", {int(u):int(known[u]) for u in range(12) if known[u]>=0})
R=fc2_w
C=R/(np.linalg.norm(R,axis=1,keepdims=True)+1e-12)
S1=C@C.T
P=np.clip(R,0,None)
D=P@fc1_w.T
D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-12)
S2=D@D.T
np.set_printoptions(precision=2,suppress=True,linewidth=300)
print("cos fc2 rows:"); print(S1)
print("cos posproj through fc1:"); print(S2)
print("fc2_b:", fc2_b.round(2))
print("rownorm:", np.linalg.norm(R,axis=1).round(2))
for u in range(12):
    o=np.argsort(-S1[u])
    print(u,"known=",int(known[u]),"top:",[(int(v),round(S1[u,v],2)) for v in o[1:5]])
