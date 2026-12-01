# WHY: analyze saved EXECUTE results of pass 1 (source logits and fc1 activations on probes) to learn the logit/feature scale; no network is run here
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = np.load('/work/pass_1.npz')
print(d.files)
Z = d['source__outputs']; Hh = d['source__fc1']; Gp = d['source__pooled']
names = ["Abys","Beng","Birm","Bomb","BrSH","MCoon","Pers","Ragd","AmBd","PitB","Bass","Beag","Cock","Sett","Kees","Leon","MinP","Newf","Pug","Samo"]
print(names)
print(Z)
print("logit mean per input:", Z.mean(1))
print("logit std per input:", Z.std(1))
print("top breed per input:", [names[i] for i in Z.argmax(1)])
print("fc1: min %.3f max %.3f mean %.3f; frac zero %.3f" % (Hh.min(), Hh.max(), Hh.mean(), (Hh == 0).mean()))
print("fc1 norm per input:", np.linalg.norm(Hh, axis=1))
print("pooled: min %.3f max %.3f mean %.3f; frac zero %.3f" % (Gp.min(), Gp.max(), Gp.mean(), (Gp == 0).mean()))
print("pooled norm per input:", np.linalg.norm(Gp, axis=1))
print("fc1 per-unit std across probes (sorted):", np.sort(Hh.std(0)))
print("fc1 per-unit mean across probes (sorted):", np.sort(Hh.mean(0)))
# check that source logits = fc2_w h + fc2_b (consistency of returned activations, uses returned h only)
fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
print("max |fc2_w h + fc2_b - returned logits|:", np.abs(Hh @ fc2_w.T + fc2_b - Z).max())
