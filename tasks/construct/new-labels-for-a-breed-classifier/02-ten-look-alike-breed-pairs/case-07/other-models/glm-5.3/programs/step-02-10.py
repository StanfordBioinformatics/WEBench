# WHY: Check candidate outputs against sums of the two source logits per class, and
# decision agreement with the class of the source's argmax breed.
import numpy as np
o = np.load("/work/execute_1_outputs.npy", allow_pickle=True)
src = np.asarray(o[0], dtype=np.float64).reshape(5,20)
cand = np.asarray(o[1], dtype=np.float64).reshape(5,10)
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
sums = np.stack([src[:,a]+src[:,b] for a,b in pairs], axis=1)
maxerr = np.max(np.abs(cand-sums))
ok = ''.join('T' if np.max(np.abs(cand[:,k]-sums[:,k]))<1e-3 else 'f' for k in range(10))
pair_of = np.zeros(20,int)
for c,(a,b) in enumerate(pairs): pair_of[a]=c; pair_of[b]=c
src_cls = pair_of[src.argmax(1)]
agree = int(np.sum(cand.argmax(1)==src_cls))
print("perclass_ok:", ok, "global_maxerr:", round(float(maxerr),6), "finite:", bool(np.all(np.isfinite(cand))))
print("cand_argmax:", cand.argmax(1).tolist(), "src_pair:", src_cls.tolist(), "agree:", agree, "/5")
