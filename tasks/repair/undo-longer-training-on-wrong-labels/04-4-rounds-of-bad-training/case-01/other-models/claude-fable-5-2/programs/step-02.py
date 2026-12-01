# WHY: Weight-only analysis of fc1: do its row means / bias / top singular directions align with the class-contrast directions of fc2 (target rows minus vanished rows) that backprop of the mislabelled loss would push along? Also compares affected contrasts with control contrasts among unaffected classes. No network is run.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=220)
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
names = ["Abyss","AmBull","PitBull","Basset","Beagle","Bengal","Boxer","EgMau","EngSet","GSP","MaineC","Staffy"]
V = [1,2,6,5,7,10]; T = [0,11]; Uq = [3,4,8,9]
m = fc1_w.mean(1)           # row means (unit space)
print("corr(row mean fc1_w, fc1_b):", np.corrcoef(m, fc1_b)[0,1])
print("fc2_w @ rowmean(fc1_w) *128 (logit response to uniform g=1):", (fc2_w @ m)*128)
print("fc2_w @ fc1_b:", fc2_w @ fc1_b)
# centered versions
mc = m - m.mean(); bc = fc1_b - fc1_b.mean()
print("corr of fc1 row-mean with each fc2 row:", [round(np.corrcoef(m, fc2_w[j])[0,1],3) for j in range(12)])
print("corr of fc1_b with each fc2 row:", [round(np.corrcoef(fc1_b, fc2_w[j])[0,1],3) for j in range(12)])
d = fc2_w[T].mean(0) - fc2_w[V].mean(0)
dA = fc2_w[0] - fc2_w[[5,7,10]].mean(0); dB = fc2_w[11] - fc2_w[[1,2,6]].mean(0)
print("corr(m, d)=%.3f corr(m,dA)=%.3f corr(m,dB)=%.3f; corr(b,d)=%.3f corr(b,dA)=%.3f corr(b,dB)=%.3f" % (
    np.corrcoef(m,d)[0,1], np.corrcoef(m,dA)[0,1], np.corrcoef(m,dB)[0,1], np.corrcoef(fc1_b,d)[0,1], np.corrcoef(fc1_b,dA)[0,1], np.corrcoef(fc1_b,dB)[0,1]))
# SVD of augmented fc1
A = np.hstack([fc1_w, fc1_b[:,None]])
Us, S, Vt = np.linalg.svd(A, full_matrices=False)
print("sing vals aug:", S[:16])
one = np.ones(128)/np.sqrt(128)
for a in range(10):
    v = Vt[a,:128]
    u = Us[:,a]
    print("sv %d: s=%.3f  v.one=%.3f  v frac pos=%.2f  v_bias=%.3f | u.one=%.3f u frac pos=%.2f | corr(u, fc2 rows):" % (a, S[a], v@one, (v>0).mean(), Vt[a,128], u@one, (u>0).mean()),
          np.array([np.corrcoef(u, fc2_w[j])[0,1] for j in range(12)]))
# how much of each fc2 row lies in the top-k left singular space of fc1
for kk in [1,2,4,8,12]:
    P = Us[:,:kk]
    print("frac of fc2 row energy in top-%d left sing space of fc1:"%kk, np.array([np.sum((P.T@fc2_w[j])**2)/np.sum(fc2_w[j]**2) for j in range(12)]))
# column-space view: W2 @ W1 (linearised g->logit map)
L = fc2_w @ fc1_w   # 12 x 128
print("L=fc2_w@fc1_w row means*128:", L.mean(1)*128)
print("L row std:", L.std(1))
print("L corr matrix:\n", np.corrcoef(L))
# fc2 column stats
cm = fc2_w.mean(0)
print("fc2 column mean stats: mean %.4f std %.4f"%(cm.mean(), cm.std()))
print("corr(fc2 col mean, fc1 row mean)=%.3f, corr(fc2 col mean, fc1_b)=%.3f" % (np.corrcoef(cm,m)[0,1], np.corrcoef(cm,fc1_b)[0,1]))
# distribution of fc1 row means and norms
print("fc1 row norms: mean %.3f std %.3f min %.3f max %.3f" % (np.linalg.norm(fc1_w,axis=1).mean(), np.linalg.norm(fc1_w,axis=1).std(), np.linalg.norm(fc1_w,axis=1).min(), np.linalg.norm(fc1_w,axis=1).max()))
print("fc1 col norms: mean %.3f std %.3f min %.3f max %.3f" % (np.linalg.norm(fc1_w,axis=0).mean(), np.linalg.norm(fc1_w,axis=0).std(), np.linalg.norm(fc1_w,axis=0).min(), np.linalg.norm(fc1_w,axis=0).max()))
print("sorted fc1 col norms:", np.sort(np.linalg.norm(fc1_w,axis=0)))
print("sorted fc2 col norms:", np.sort(np.linalg.norm(fc2_w,axis=0)))
print("sorted fc1 row means:", np.sort(m))
