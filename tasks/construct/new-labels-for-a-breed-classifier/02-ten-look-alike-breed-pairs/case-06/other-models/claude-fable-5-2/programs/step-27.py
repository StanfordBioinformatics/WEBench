# WHY: analyze EXECUTE results: check that returned candidate logits match the stated linear combinations of returned source logits (implementation check), and compare candidates' decisions with the source's merged decisions on the 64 scene probes
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
cls_names = ["Bass/Beag","MCoon/Pers","Kees/Samo","Leon/Newf","Bomb/BrSH","Abys/Beng","MinP/Pug","AmBd/PitB","Cock/Sett","Birm/Ragd"]
Zs = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'][5:] for p in range(2, 8)], 0)[:64]
C1 = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_lda6__outputs'] for p in range(8, 12)], 0)
C0 = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_mean__outputs'] for p in range(12, 16)], 0)
P = np.zeros((10, 20))
for c,(a,b) in enumerate(pairs):
    P[c, a] = 0.5; P[c, b] = 0.5
A6 = np.load('/work/cand_lda6_A.npz')['A']
ans = np.load('/work/cand_lda6.npz')
b2 = np.asarray(W['fc2_b'])
pm = np.stack([(Zs[:, a] + Zs[:, b])/2 for a, b in pairs], 1)      # pair means of returned source logits
print("C0 check: max |returned C0 logits - pair-mean of returned source logits| =", np.abs(C0 - pm).max())
resid = C1 - Zs @ A6.T
print("C1 check: (returned C1 logits - A6 @ returned source logits) per-class std over inputs:", resid.std(0).max(), " mean:", resid.mean(0))
print("          expected constant (new_fc2_b - A6 @ fc2_b):", ans['new_fc2_b'] - A6 @ b2)
# decisions
lse = np.stack([np.logaddexp(Zs[:, a], Zs[:, b]) for a, b in pairs], 1)
mx = np.stack([np.maximum(Zs[:, a], Zs[:, b]) for a, b in pairs], 1)
d_lse = lse.argmax(1); d_max = mx.argmax(1); d0 = C0.argmax(1); d1 = C1.argmax(1)
print("agreement with source LSE-merge: C0 (pair-mean) %.3f, C1 (LDA k=6) %.3f ; with source max-merge: C0 %.3f, C1 %.3f ; C0 vs C1 %.3f" % ((d0 == d_lse).mean(), (d1 == d_lse).mean(), (d0 == d_max).mean(), (d1 == d_max).mean(), (d0 == d1).mean()))
print("%-11s %8s %8s %8s %8s" % ("class", "LSE", "max", "C0", "C1"))
for c in range(10):
    print("%-11s %8d %8d %8d %8d" % (cls_names[c], (d_lse == c).sum(), (d_max == c).sum(), (d0 == c).sum(), (d1 == c).sum()))
# where they differ
for i in np.where(d0 != d1)[0]:
    print("probe %2d: LSE->%s  C0->%s  C1->%s" % (i, cls_names[d_lse[i]], cls_names[d0[i]], cls_names[d1[i]]))
# margin statistics of the candidates
s1 = np.sort(C1, 1); s0 = np.sort(C0, 1)
print("mean top1-top2 margin: C0 %.2f  C1 %.2f ; source LSE-merge %.2f" % ((s0[:, -1]-s0[:, -2]).mean(), (s1[:, -1]-s1[:, -2]).mean(), (np.sort(lse,1)[:, -1]-np.sort(lse,1)[:, -2]).mean()))
