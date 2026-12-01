# WHY: Load the two saved EXECUTE outputs (16 pilot + 16 color probes), z-score each
# unit's response profile, and compute inter-unit profile correlations. Units trained
# on look-alike breeds should have correlated response profiles; anchors u7 (Pom),
# u8 (Wheaten), u11 (Scottie) identify the groups.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
k1 = [k for k in d1.files]; k2 = [k for k in d2.files]
O = np.vstack([d1[k1[0]], d2[k2[0]]])   # 32 x 12
print("probes", O.shape)
Z = (O - O.mean(0)) / (O.std(0) + 1e-9)
C = np.corrcoef(Z.T)
np.set_printoptions(precision=2, suppress=True, linewidth=250)
print("profile corr:"); print(C)
for a,name in [(7,'POM'),(8,'WHEATEN'),(11,'SCOTTIE')]:
    o = np.argsort(-np.abs(C[a])); o = [x for x in o if x!=a]
    print(f"anchor u{a} ({name}) top corr:", [(int(v), round(float(C[a,v]),2)) for v in o[:6]])
