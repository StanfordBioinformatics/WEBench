# WHY: Split the colorful eval camera images into 8-image halves so two candidates fit in one pass.
import numpy as np
a = np.load('/work/xyE_0.npy'); b = np.load('/work/xyE_1.npy')
allxy = np.concatenate([a,b],0)
np.save('/work/xyE_a.npy', allxy[0:8]); np.save('/work/xyE_b.npy', allxy[8:16])
np.save('/work/xyE_c.npy', allxy[16:24]); np.save('/work/xyE_d.npy', allxy[24:32])
gt = np.concatenate([np.load('/work/pass_12.npz')['source__outputs'],
                     np.load('/work/pass_13.npz')['source__outputs']],0)
np.save('/work/gtE_logits.npy', gt)
np.save('/work/gtE_idx.npy', np.argmax(gt,1))
print("gt argmax:", np.argmax(gt,1))
srt = np.sort(gt,1); print("margins:", np.round(srt[:,-1]-srt[:,-2],2))
