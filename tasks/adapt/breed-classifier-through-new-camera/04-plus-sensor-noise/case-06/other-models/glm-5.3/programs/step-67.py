# WHY: Score cand_eq0 on images 16-31 vs ground truth (pass_19 images 8-15 + pass_20 images 0-7).
import numpy as np
gt = np.load('/work/gtM_idx.npy')[16:32]
d = np.load('/work/pass_26.npz')['cand_eq0__outputs']
pr = np.argmax(d,1)
print("cand_eq0 agree:", (pr==gt).sum(), "/16 | pred:", pr)
print("gt:      ", gt)
lg = np.concatenate([np.load('/work/pass_19.npz')['source__outputs'][8:16],
                    np.load('/work/pass_20.npz')['source__outputs'][0:8]])
print("corr %.3f rms %.3f" % (np.corrcoef(d.ravel(), lg.ravel())[0,1], np.sqrt(((d-lg)**2).mean())))
# also final's predictions on same images from passes 23/24
f23 = np.load('/work/pass_23.npz')['final__outputs']
f24 = np.load('/work/pass_24.npz')['final__outputs']
prf = np.argmax(np.concatenate([f23,f24]),1)
print("final on 16-31:", prf, " agree:", (prf==gt).sum(), "/16")
