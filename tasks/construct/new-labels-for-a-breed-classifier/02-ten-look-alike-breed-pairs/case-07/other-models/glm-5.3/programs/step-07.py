# WHY: Compact verification that the candidate's outputs equal the sums of the two
# source logits per class on all inputs, and that its decisions agree with the class
# of the source's argmax breed.
import numpy as np
d = np.load("/work/pass_1.npz")
src = np.asarray(d["source__outputs"], dtype=np.float64).reshape(5,20)
cand = np.asarray(d["answer__outputs"], dtype=np.float64).reshape(5,10)
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
sums = np.stack([src[:,a]+src[:,b] for a,b in pairs], axis=1)
maxerr = float(np.max(np.abs(cand-sums)))
pair_of = np.zeros(20,int)
for c,(a,b) in enumerate(pairs): pair_of[a]=c; pair_of[b]=c
agree = int(np.sum(cand.argmax(1)==pair_of[src.argmax(1)]))
print("maxerr:", round(maxerr,6), "| finite:", bool(np.all(np.isfinite(cand))),
      "| src_argmax:", src.argmax(1).tolist(), "| cand_argmax:", cand.argmax(1).tolist(),
      "| pair_agree:", agree, "/5")
