# WHY: Analyse source outputs returned by passes 1-8 (128 probe images): mean fc1 activation, relation between mean source logits and squared row norms (offset mechanism), and how the class decision of the "mean of the two breed logits" rule differs from the mixture rule log(exp z_a + exp z_b), both computed from the returned source logits. Analysis of EXECUTE results only.
import numpy as np, json
np.set_printoptions(linewidth=220, precision=3, suppress=True)
Z = []; Hh = []
for p in range(1, 9):
    d = np.load("/work/pass_%d.npz" % p)
    Z.append(d["source__outputs"]); Hh.append(d["source__fc1"])
Z = np.concatenate(Z); Hh = np.concatenate(Hh)
N = len(Z); print("N =", N)
fc2_w = np.array(W['fc2_w']); fc2_b = np.array(W['fc2_b'])
classes = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
cls_of = np.zeros(20,int)
for c,(a,b) in enumerate(classes): cls_of[a]=c; cls_of[b]=c
n=128; u1 = np.ones(n)/np.sqrt(n)
Wt = fc2_w - fc2_w.mean(0, keepdims=True); Wp = Wt - np.outer(Wt@u1, u1); Kp = Wp@Wp.T; kd = np.diag(Kp)
mh = Hh.mean(1)
print("mean fc1 activation per image: mean %.3f sd %.3f min %.3f max %.3f" % (mh.mean(), mh.std(), mh.min(), mh.max()))
mu = Hh.mean(0)
print("mean activation vector: min %.3f max %.3f sd across units %.3f ; cos(mu, ones) = %.3f" % (mu.min(), mu.max(), mu.std(), mu.sum()/np.linalg.norm(mu)/np.sqrt(n)))
zbar = Z.mean(0)
print("mean source logit per breed:", zbar)
print("corr(mean logit, Kperp_vv) = %.3f ; corr(row sums, Kperp_vv) = %.3f" % (np.corrcoef(zbar, kd)[0,1], np.corrcoef(fc2_w.sum(1), kd)[0,1]))
print("sd of each source logit across probes:", Z.std(0))
print("corr(var of logit, K_vv) = %.3f ; var/K ratio:" % np.corrcoef(Z.var(0), np.diag(Wt@Wt.T))[0,1], Z.var(0)/np.diag(Wt@Wt.T))
# decision rules computed from returned source logits
A = np.array([[Z[:,a], Z[:,b]] for a,b in classes])   # [10,2,N]
lse = np.logaddexp(A[:,0], A[:,1]).T                   # [N,10]
mean = (0.5*(A[:,0]+A[:,1])).T
top = cls_of[Z.argmax(1)]
p_lse = lse.argmax(1); p_mean = mean.argmax(1)
print("class of top breed vs LSE rule agreement: %.3f" % (top==p_lse).mean())
print("mean-of-logits rule vs LSE rule agreement: %.3f ; vs class-of-top-breed: %.3f" % ((p_mean==p_lse).mean(), (p_mean==top).mean()))
print("predicted class counts  LSE :", np.bincount(p_lse, minlength=10))
print("predicted class counts  mean:", np.bincount(p_mean, minlength=10))
d2 = np.array([np.sum((Wp[a]-Wp[b])**2) for a,b in classes])
print("|Delta_c|^2:", d2)
# gap between LSE and mean per class = |z_a - z_b|/2 + softplus term ; average over probes
gap = (lse - mean)
print("mean (LSE - mean-of-logits) per class over probes:", gap.mean(0))
print("corr(mean gap, |Delta|^2) = %.3f" % np.corrcoef(gap.mean(0), d2)[0,1])
print("top-breed counts:", np.bincount(Z.argmax(1), minlength=20))
# transitions: where mean rule differs from LSE rule
diff = np.where(p_mean != p_lse)[0]
tr = np.zeros((10,10), int)
for i in diff: tr[p_lse[i], p_mean[i]] += 1
print("disagreements (row = LSE class, col = mean-rule class):"); print(tr)
np.savez("/work/probe_source_1_8.npz", Z=Z, H=Hh)
