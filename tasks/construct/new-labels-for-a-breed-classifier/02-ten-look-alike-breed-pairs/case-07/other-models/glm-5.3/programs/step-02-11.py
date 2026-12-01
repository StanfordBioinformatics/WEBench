# WHY: Print the decision-agreement line that was cut off.
import numpy as np
o = np.load("/work/execute_1_outputs.npy", allow_pickle=True)
src = np.asarray(o[0], dtype=np.float64).reshape(5,20)
cand = np.asarray(o[1], dtype=np.float64).reshape(5,10)
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
pair_of = np.zeros(20,int)
for c,(a,b) in enumerate(pairs): pair_of[a]=c; pair_of[b]=c
src_cls = pair_of[src.argmax(1)]
print("cand_argmax:", cand.argmax(1).tolist(), "src_pair:", src_cls.tolist(),
      "agree:", int(np.sum(cand.argmax(1)==src_cls)), "of5",
      "margin_mean:", round(float(np.mean(cand.max(1)-np.sort(cand,1)[:,-2])),3))
