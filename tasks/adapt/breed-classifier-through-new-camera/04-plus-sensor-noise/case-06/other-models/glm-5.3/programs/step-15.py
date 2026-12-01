# WHY: Compare the source's argmax on the exact per-pixel inverse camera image with its
# argmax on the original photos (48 eval images). This is the ceiling for any per-pixel
# folding (blur + clipping + noise cost, without my affine approximation error).
import numpy as np
xp  = np.load('/work/eval_xp.npy')          # photos
res = {}
for i in [1,2,3]:
    d = np.load(f'/work/pass_{i}.npz')
    res[i] = d['source__outputs']
gt = np.concatenate([res[1], res[2], res[3]], axis=0)   # [48,12] source on photos
idx = np.argmax(gt, axis=1)
print("source(photo) argmax histogram:", np.bincount(idx, minlength=12))

idr = {}
for i in [4,5,6]:
    d = np.load(f'/work/pass_{i}.npz')
    idr[i] = d['source__outputs']
idl = np.concatenate([idr[4], idr[5], idr[6]], axis=0)
idx2 = np.argmax(idl, axis=1)
print("source(ideal-inverse) argmax histogram:", np.bincount(idx2, minlength=12))
agree = (idx == idx2).sum()
print("agreement ideal-inverse vs photo: %d / %d" % (agree, len(idx)))
print("logit L2 diff rms per class:", np.sqrt(((gt-idl)**2).mean()))
for k in range(12):
    pass
np.save('/work/gt_idx.npy', idx)
np.save('/work/gt_logits.npy', gt)
np.save('/work/ideal_logits.npy', idl)
