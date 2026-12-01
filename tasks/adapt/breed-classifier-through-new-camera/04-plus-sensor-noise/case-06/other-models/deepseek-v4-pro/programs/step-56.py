# WHY: Compare candidate14 predictions (pass11) with source predictions (pass9) on batch 0-15.
import numpy as np

pass9 = np.load('/work/pass_9.npz')
src = pass9['source__outputs']  # (16,12)
pass11 = np.load('/work/pass_11.npz')
c14 = pass11['candidate14__outputs']  # (16,12)

src_preds = np.argmax(src, axis=1)
c14_preds = np.argmax(c14, axis=1)
print("Source preds (orig):", src_preds)
print("Cand14 preds (cam):", c14_preds)
print("Match:", np.sum(src_preds == c14_preds), "/", len(src_preds))
