# WHY: Score the pooled-fit candidate on structured eval images 0-15 vs source(photo).
import numpy as np
src_out = np.concatenate([np.load('/work/pass_9.npz')['source__outputs'],
                           np.load('/work/pass_10.npz')['source__outputs']], axis=0)
np.save('/work/gtS_logits.npy', src_out)
gtS = np.argmax(src_out, axis=1)
np.save('/work/gtS_idx.npy', gtS)
pool = np.load('/work/pass_11.npz')['pool__outputs']
pr = np.argmax(pool, axis=1)
agree = (pr == gtS[:16])
print("pool agreement structured 0-15: %d/16" % agree.sum())
print("gt:      ", gtS[:16])
print("cand:    ", pr)
srt = np.sort(src_out, axis=1); marg = srt[:,-1]-srt[:,-2]
print("margins: ", np.round(marg[:16],2))
print("logit corr:", np.corrcoef(pool.ravel(), src_out[:16].ravel())[0,1])
print("rms diff:", np.sqrt(((pool-src_out[:16])**2).mean()))
