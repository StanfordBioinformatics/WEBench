# WHY: Per-hidden-unit table (fc1 row mean s_k, fc1 bias, fc2 column by group) sorted by s_k, to see which class "detector" units were pushed up/down by the fine-tune; weights-only inspection.
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
fc1_w = np.array(W['fc1_w']); fc1_b = np.array(W['fc1_b']); fc2_w = np.array(W['fc2_w']); fc2_b = np.array(W['fc2_b'])
order = [0,1,3,10, 2,4,7,9, 5,6,8,11]
names = ["AmB","Pit","Box","Sta","Bom","Bri","Rus","Sph","GrP","Hav","Sam","Whe"]
s = fc1_w.mean(1)
idx = np.argsort(s)
print("  k    s_k    b1_k  | " + " ".join("%5s"%n for n in names[:4]) + " | " + " ".join("%5s"%n for n in names[4:8]) + " | " + " ".join("%5s"%n for n in names[8:]))
for k in idx:
    col = fc2_w[order, k]
    print("%3d %+.4f %+.3f | "%(k, s[k], fc1_b[k]) + " ".join("%+.2f"%v for v in col[:4]) + " | " + " ".join("%+.2f"%v for v in col[4:8]) + " | " + " ".join("%+.2f"%v for v in col[8:]))
print("fc2_b (full precision):", [float("%.6f"%v) for v in fc2_b])
