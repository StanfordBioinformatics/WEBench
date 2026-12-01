# WHY: Evaluate answer.npz performance on cam_batch_0_15 vs source on orig_batch_0_15.
import numpy as np

pass9 = np.load('/work/pass_9.npz')
src = pass9['source__outputs']
pass12 = np.load('/work/pass_12.npz')
ans = pass12['answer__outputs']

src_preds = np.argmax(src, axis=1)
ans_preds = np.argmax(ans, axis=1)
print("Source (orig):", src_preds)
print("Answer (cam):", ans_preds)
print("Match:", np.sum(src_preds == ans_preds), "/", len(src_preds))
