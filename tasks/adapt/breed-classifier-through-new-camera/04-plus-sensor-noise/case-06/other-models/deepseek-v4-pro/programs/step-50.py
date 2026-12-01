# WHY: Compute agreement between source on original and candidate12 on camera for batch 0-15.
import numpy as np

pass9 = np.load('/work/pass_9.npz')
src = pass9['source__outputs']  # (16,12)
pass10 = np.load('/work/pass_10.npz')
c12 = pass10['candidate12__outputs']  # (16,12)

src_preds = np.argmax(src, axis=1)
c12_preds = np.argmax(c12, axis=1)
print("Source preds (orig):", src_preds)
print("Cand12 preds (cam):", c12_preds)
print("Match:", np.sum(src_preds == c12_preds), "/", len(src_preds))
