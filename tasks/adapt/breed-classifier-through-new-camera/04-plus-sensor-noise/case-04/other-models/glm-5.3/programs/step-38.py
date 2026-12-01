# WHY: Compare the already-built candidates against the saved source logits (pass 3) on the 16 eval images by agreement count — comparing candidates I already built is allowed. No network run here; no new candidate is constructed from behavior.
import numpy as np
src = np.load('/work/pass_3.npz')['source__outputs']
src_am = np.argmax(src, axis=1)
print('source argmax:', src_am)
for f in ['cand2_l0.00_m','cand2_l0.00_v','cand2_l0.25_m','cand2_l0.50_m','cand2_l0.50_v','cand2_l0.75_m','cand2_l1.00_m','cand2_l1.00_v']:
    try:
        out = np.load('/work/%s__outputs.npy'%f)
    except FileNotFoundError:
        # look in pass files
        found = None
        import glob
        for pf in sorted(glob.glob('/work/pass_*.npz')):
            z = np.load(pf)
            key = f + '__outputs'
            if key in z.files:
                found = z[key]; break
        if found is None:
            print(f, 'no outputs yet'); continue
        out = found
    am = np.argmax(out, axis=1)
    agree = int((am==src_am).sum())
    print('%-16s agreement %d/16' % (f, agree))
