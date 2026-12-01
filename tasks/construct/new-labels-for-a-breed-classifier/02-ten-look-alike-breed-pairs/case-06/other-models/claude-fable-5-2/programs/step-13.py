# WHY: analyze returned source outputs of passes 2-7 (96 probes): logit scale, covariance vs weight Gram, pair-gap statistics (analysis of EXECUTE results only)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=230)
Z = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'] for p in range(2, 8)], 0)
Hh = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__fc1'] for p in range(2, 8)], 0)
kind = np.tile(np.array([0]*5 + [1]*11), 6)   # 0 = colour field, 1 = blob scene
names = ["Abys","Beng","Birm","Bomb","BrSH","MCoon","Pers","Ragd","AmBd","PitB","Bass","Beag","Cock","Sett","Kees","Leon","MinP","Newf","Pug","Samo"]
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
cls_names = ["Bass/Beag","MCoon/Pers","Kees/Samo","Leon/Newf","Bomb/BrSH","Abys/Beng","MinP/Pug","AmBd/PitB","Cock/Sett","Birm/Ragd"]
fc2_w = np.asarray(W['fc2_w'])
print("n probes:", Z.shape, " fc1 norm mean:", np.linalg.norm(Hh,axis=1).mean())
print("per-input logit std: fields %.2f  scenes %.2f" % (Z[kind==0].std(1).mean(), Z[kind==1].std(1).mean()))
srt = np.sort(Z, 1)
print("top1 - mean: fields %.2f scenes %.2f ; top1-top2: fields %.2f scenes %.2f" % ((srt[kind==0,-1]-Z[kind==0].mean(1)).mean(), (srt[kind==1,-1]-Z[kind==1].mean(1)).mean(), (srt[kind==0,-1]-srt[kind==0,-2]).mean(), (srt[kind==1,-1]-srt[kind==1,-2]).mean()))
top = Z.argmax(1)
print("top-breed counts:", dict(zip(names, np.bincount(top, minlength=20))))
print("mean logit per breed:", Z.mean(0))
Zc = Z - Z.mean(1, keepdims=True)
S = np.cov(Zc.T)
Wc = fc2_w - fc2_w.mean(0, keepdims=True)
G = Wc @ Wc.T
print("probe var of centred logits:", np.diag(S))
print("G diag:", np.diag(G))
print("ratio var/Gdiag:", np.diag(S)/np.diag(G))
iu = np.triu_indices(20, 1)
dS = np.sqrt(np.diag(S)); dG = np.sqrt(np.diag(G))
CS = S/np.outer(dS,dS); CG = G/np.outer(dG,dG)
print("corr between off-diag correlations (probe-logit corr vs weight cosine): %.3f" % np.corrcoef(CS[iu], CG[iu])[0,1])
print("overall scale tr(S)/tr(G) = %.2f" % (np.trace(S)/np.trace(G)))
for c,(a,b) in enumerate(pairs):
    D = Z[:,a]-Z[:,b]
    dw2 = np.sum((fc2_w[a]-fc2_w[b])**2)
    print("%-11s |dw|^2=%.2f  wcos=%5.2f  probe corr(za,zb)=%5.2f  mean(D)=%6.2f  std(D)=%5.2f (fields %.2f, scenes %.2f)  var(D)/|dw|^2=%5.2f  mean|D|=%.2f" % (cls_names[c], dw2, CG[a,b], CS[a,b], D.mean(), D.std(), D[kind==0].std(), D[kind==1].std(), D.var()/dw2, np.abs(D).mean()))
ev, U = np.linalg.eigh(S)
print("eigenvalues of probe logit covariance:", ev[::-1])
evG = np.linalg.eigvalsh(G)
print("eigenvalues of G:", evG[::-1])
for j in range(1, 4):
    u = U[:, -j]
    print("probe-cov eigvec %d:" % j, dict(zip(names, np.round(u, 2))))
