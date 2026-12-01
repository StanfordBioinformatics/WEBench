# WHY: analyse EXECUTE results of passes 1-5 (agreement, logit shifts) and prepare diagnostic inputs: noise-free camera images with/without blur (to verify the folding convention exactly and to separate noise from deterministic distortion)
import numpy as np, sys
sys.path.insert(0,'/work')
import synth as S
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def load(i):
    d = np.load('/work/pass_%d.npz' % i, allow_pickle=True)
    return {k: d[k] for k in d.files}
r = {i: load(i) for i in range(1,6)}
print({i: {k: v.shape for k,v in r[i].items()} for i in r})
src = r[1]['source__outputs']; treg = r[2]['source__outputs']; ttan = r[3]['source__outputs']; l1 = r[4]['cand_L1__outputs']; n0 = r[5]['cand_N0__outputs']
def rep(name, out, ref=src):
    d = out - ref
    agree = (out.argmax(1) == ref.argmax(1))
    srt = np.sort(ref, 1); margin = srt[:,-1]-srt[:,-2]
    dc = d - d.mean(1, keepdims=True)
    print("%-10s agree %2d/%d  rms logit err %.3f  rms centred err %.3f  mean shift per class %s" % (name, agree.sum(), len(ref), np.sqrt((d**2).mean()), np.sqrt((dc**2).mean()), d.mean(0)))
    return agree
print("source argmax", src.argmax(1)); srt = np.sort(src,1); print("source margins", srt[:,-1]-srt[:,-2])
for nm, o in [('tone_reg', treg), ('tone_tan', ttan), ('L1 cam', l1), ('N0 cam', n0)]:
    a = rep(nm, o); print("    argmax", o.argmax(1), "agree", a.astype(int))
print("source logit std across images per class", src.std(0))
# correlation between error vectors of different conditions
def cen(d): return d - d.mean(1, keepdims=True)
for a,b,nm in [(l1-src, n0-src, 'L1 vs N0'), (l1-src, treg-src, 'L1 vs tone_reg'), (n0-src, ttan-src, 'N0 vs tone_tan')]:
    print(nm, "corr of logit errors: %.3f" % np.corrcoef(cen(a).ravel(), cen(b).ravel())[0,1])
P = np.load('/work/photos.npy')
idx = np.arange(16)
Ynb = np.array([S.camera(P[i], W, None, do_blur=False) for i in idx])   # no blur, no noise
Yb = np.array([S.camera(P[i], W, None, do_blur=True) for i in idx])     # blur, no noise
np.save('/work/in_diag_N0.npy', np.concatenate([(Ynb[:8]-0.5)/0.25, (Yb[:8]-0.5)/0.25]))
np.save('/work/in_cam_nonoise_0_16.npy', (Yb-0.5)/0.25)
print("saved diagnostic inputs", np.load('/work/in_diag_N0.npy').shape)
