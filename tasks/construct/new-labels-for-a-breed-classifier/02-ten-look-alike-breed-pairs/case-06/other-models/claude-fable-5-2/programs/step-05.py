# WHY: analyze returned source logits from pass 1: spread of pair gaps Delta_c = z_a - z_b and of single logits, compared with weight norms (analysis of EXECUTE results only)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = np.load('/work/pass_1.npz')
Z = d['source__outputs']; Hh = d['source__fc1']
fc2_w = np.asarray(W['fc2_w'])
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
cls_names = ["Bass/Beag","MCoon/Pers","Kees/Samo","Leon/Newf","Bomb/BrSH","Abys/Beng","MinP/Pug","AmBd/PitB","Cock/Sett","Birm/Ragd"]
for c,(a,b) in enumerate(pairs):
    D = Z[:,a]-Z[:,b]
    dw2 = np.sum((fc2_w[a]-fc2_w[b])**2)
    print("%-11s |dw|^2=%.2f  mean(D)=%6.2f  std(D)=%5.2f  E[D^2]=%6.2f  E[D^2]/|dw|^2=%5.2f   D over natural-like probes(0-7): std=%.2f" % (cls_names[c], dw2, D.mean(), D.std(), (D**2).mean(), (D**2).mean()/dw2, D[:8].std()))
print("per-breed logit std across probes:", Z.std(0))
print("per-breed logit std / |w_k|:", Z.std(0)/np.linalg.norm(fc2_w,axis=1))
Zc = Z - Z.mean(1, keepdims=True)
print("per-breed centred-logit std across probes:", Zc.std(0))
print("top1-top2 gaps:", np.sort(Z,1)[:,-1]-np.sort(Z,1)[:,-2])
# feature covariance summary on probes
Hc = Hh - Hh.mean(0)
ev = np.linalg.svd(Hc, compute_uv=False)**2/(len(Hh)-1)
print("eigenvalues of probe covariance of fc1 (top 15):", ev[:15], " trace:", ev.sum())
