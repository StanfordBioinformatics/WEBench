# WHY: inspect, per scene probe, the source's merged decisions (from returned source logits) next to the returned decisions of the two pre-built candidates, focusing on the Keeshond/Samoyed and MinPin/Pug classes (analysis of EXECUTE results only)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
names = ["Abys","Beng","Birm","Bomb","BrSH","MCoon","Pers","Ragd","AmBd","PitB","Bass","Beag","Cock","Sett","Kees","Leon","MinP","Newf","Pug","Samo"]
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
cn = ["Bass/Beag","MCoon/Pers","Kees/Samo","Leon/Newf","Bomb/BrSH","Abys/Beng","MinP/Pug","AmBd/PitB","Cock/Sett","Birm/Ragd"]
Zs = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'][5:] for p in range(2, 8)], 0)[:64]
C1 = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_lda6__outputs'] for p in range(8, 12)], 0)
C0 = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_mean__outputs'] for p in range(12, 16)], 0)
lse = np.stack([np.logaddexp(Zs[:, a], Zs[:, b]) for a, b in pairs], 1)
d_lse = lse.argmax(1); d0 = C0.argmax(1); d1 = C1.argmax(1)
top = Zs.argmax(1)
zm = Zs.mean(1)
print("idx top-breed(z-mean)  2nd-breed | LSE-merge (margin) | C0 | C1 | Kees-mean Samo-mean | MinP-mean Pug-mean")
for i in range(64):
    o = np.argsort(-Zs[i])
    ls = np.sort(lse[i])
    flag = "" if (d0[i] == d_lse[i] and d1[i] == d_lse[i]) else "  <--"
    print("%2d  %-5s(%4.1f) %-5s(%4.1f) | %-10s (%.2f) | %-10s | %-10s | %5.1f %5.1f | %5.1f %5.1f%s" % (i, names[o[0]], Zs[i,o[0]]-zm[i], names[o[1]], Zs[i,o[1]]-zm[i], cn[d_lse[i]], ls[-1]-ls[-2], cn[d0[i]], cn[d1[i]], Zs[i,14]-zm[i], Zs[i,19]-zm[i], Zs[i,16]-zm[i], Zs[i,18]-zm[i], flag))
