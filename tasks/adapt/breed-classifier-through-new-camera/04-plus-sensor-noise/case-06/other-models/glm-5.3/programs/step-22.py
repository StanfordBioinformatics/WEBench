# WHY: Score candidate ls_avg against the source's photo argmax on eval images 0-31.
import numpy as np
gt = np.load('/work/gt_idx.npy')
sc = 0
for pi, lo, hi in [(7,0,16),(8,16,32)]:
    d = np.load(f'/work/pass_{pi}.npz')
    key = [k for k in d.files if k.endswith('outputs')][0]
    out = d[key][lo:hi] if d[key].shape[0]>16 else d[key]
    pr = np.argmax(out, axis=1)
    sc += (pr == gt[lo:hi]).sum()
print("ls_avg agreement on eval 0-31: %d/32" % sc)
# margins
d7 = np.load('/work/pass_7.npz')['ls_avg__outputs']
d8 = np.load('/work/pass_8.npz')['ls_avg__outputs']
cand = np.concatenate([d7,d8])
src  = np.load('/work/gt_logits.npy')[:32]
agree = (np.argmax(cand,1)==gt[:32])
print("per-image agree:", agree.astype(int))
ms = np.sort(np.load('/work/gt_logits.npy'),axis=1)
marg = ms[:,-1]-ms[:,-2]
for thr in [0.5,1,2]:
    sel = marg[:32]>=thr
    print(f"margin>={thr}: agree {agree[sel].sum()}/{sel.sum()}")
print("logit corr with source(photo):", np.corrcoef(cand.ravel(), src.ravel())[0,1])
print("rms logit diff:", np.sqrt(((cand-src)**2).mean()))
