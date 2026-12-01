# WHY: Compute agreement conditional on the source's confidence margin, pooled over all
# measured pet-like images (mixed eval 0-31 + fresh 0-15). Real hidden photos are
# in-distribution for the source, so they correspond to the high-margin regime.
import numpy as np
# ground truth logits per set
gtM = np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in [18,19,20]],0)  # 48 mixed
gtF = np.concatenate([np.load('/work/pass_29.npz')['source__outputs'],
                      np.load('/work/pass_32.npz')['source__outputs']],0)  # 16 fresh
# answer predictions (mixed 0-31 from pass_27 (0-15) and pass_26 (16-31); fresh from pass_30, pass_31)
ans_m = np.concatenate([np.load('/work/pass_27.npz')['cand_eq0__outputs'],
                        np.load('/work/pass_26.npz')['cand_eq0__outputs']],0)  # images 0-31
ans_f = np.concatenate([np.load('/work/pass_30.npz')['answer__outputs'],
                        np.load('/work/pass_31.npz')['answer__outputs']],0)
# mixed images 0-31 are pet-like (petA 0-15, petB 16-31)
gt = np.concatenate([gtM[:32], gtF])
pr = np.concatenate([ans_m, ans_f])
agree = (np.argmax(pr,1)==np.argmax(gt,1))
marg = np.sort(gt,1)[:,-1]-np.sort(gt,1)[:,-2]
print("total agreement on 48 pet-like synthetic images: %d/48 = %.1f%%" % (agree.sum(), 100*agree.mean()))
for lo,hi in [(0,0.5),(0.5,1),(1,2),(2,3),(3,99)]:
    sel = (marg>=lo)&(marg<hi)
    if sel.sum():
        print(f"margin in [{lo},{hi}): n={sel.sum():2d} agree={agree[sel].sum():2d} ({100*agree[sel].mean():.0f}%)")
sel = marg>=1
print(f"margin >= 1: n={sel.sum()} agree={agree[sel].sum()} ({100*agree[sel].mean():.0f}%)")
sel = marg>=2
print(f"margin >= 2: n={sel.sum()} agree={agree[sel].sum()} ({100*agree[sel].mean():.0f}%)")
