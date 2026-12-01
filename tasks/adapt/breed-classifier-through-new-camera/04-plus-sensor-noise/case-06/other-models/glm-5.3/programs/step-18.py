# WHY: (1) Build a 4th candidate = average of the three LS conv1 fits (prior-robust).
# (2) Examine the source's logit margins on the 48 eval photos to identify the confident subset.
import numpy as np
src_names = ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b',
             'conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']
fits = {}
for kind in ['bal','smo','fur']:
    d = np.load(f'/work/ls_{kind}.npz')
    fits[kind] = (d['conv1_w'].copy(), d['conv1_b'].copy())
wa = sum(f[0] for f in fits.values())/3.0
ba = sum(f[1] for f in fits.values())/3.0
base = {n: np.asarray(W[n], dtype=np.float64) for n in src_names}
np.savez('/work/ls_avg.npz', **{**base, 'conv1_w': wa, 'conv1_b': ba})
print("avg candidate saved; w absmax %.2f" % np.abs(wa).max())

gt = np.load('/work/gt_logits.npy')
srt = np.sort(gt, axis=1)
margin = srt[:,-1] - srt[:,-2]
print("\nsource margins on 48 synthetic photos (sorted):")
print(np.round(np.sort(margin),2))
for thr in [0.5, 1, 2, 3]:
    print(f"margin >= {thr}: {(margin>=thr).sum()} images")
print("mean margin:", margin.mean())
