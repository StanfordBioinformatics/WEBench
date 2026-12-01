# WHY: Compute agreement of candidate3 on batch 0-15 from pass_15.
import numpy as np

pass9 = np.load('/work/pass_9.npz')['source__outputs']
src_preds = np.argmax(pass9, axis=1)
print("Source preds:", src_preds)

c3 = np.load('/work/pass_15.npz')['candidate3__outputs']
c3_preds = np.argmax(c3, axis=1)
print("Candidate3 preds:", c3_preds)
print("Match:", np.sum(c3_preds == src_preds), "/", len(src_preds))
