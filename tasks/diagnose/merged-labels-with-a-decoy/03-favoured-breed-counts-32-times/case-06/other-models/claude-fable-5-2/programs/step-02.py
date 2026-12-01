# WHY: Weights-only statistics to separate merge from decoy: per-row quantiles of fc2_w, relation between fc1 row sums r_k (uniform Adam row shifts of fc1) and fc2 columns (which classes each hidden unit supports), regression of r on fc2 rows (least squares between weight tensors).
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
names = ["AmBulldog","PitBull","Basset","Beagle","Bombay","Boxer","BritSH","EngSetter","GSPointer","RussBlue","Sphynx","Staff"]
grp = {0:"A",1:"A",5:"A",11:"A",2:"B",3:"B",7:"B",8:"B",4:"C",6:"C",9:"C",10:"C"}
order = [0,1,5,11,2,3,7,8,4,6,9,10]
fc1_w = np.asarray(W["fc1_w"]); fc1_b = np.asarray(W["fc1_b"]); fc2_w = np.asarray(W["fc2_w"]); fc2_b = np.asarray(W["fc2_b"])
print("fc2_w per-row quantiles (min,5,25,50,75,95,max), #>0.08, #<-0.08")
for j in order:
    w = fc2_w[j]
    qs = np.quantile(w,[0,0.05,0.25,0.5,0.75,0.95,1])
    print(grp[j], names[j].ljust(10), qs, int((w>0.08).sum()), int((w<-0.08).sum()), "skew %.2f" % (((w-w.mean())**3).mean()/w.std()**3))
r = fc1_w.sum(1)
print("\nhist of fc1 row sums r:", np.histogram(r, bins=np.arange(-4,5,0.5))[0])
print("corr(r, fc1_b) = %.3f" % np.corrcoef(r, fc1_b)[0,1])
print("fc1 row norms min/max:", np.linalg.norm(fc1_w,axis=1).min(), np.linalg.norm(fc1_w,axis=1).max())
# centered rows (remove row sum) std
cen = fc1_w - fc1_w.mean(1,keepdims=True)
print("std of row-centered fc1:", cen.std(), " std of row means:", fc1_w.mean(1).std())
print("\nper class: corr(w_j, r), corr(w_j, fc1_b), w_j.r")
for j in order:
    print(grp[j], names[j].ljust(10), "corr(w_j,r)=%.3f  corr(w_j,b1)=%.3f  w_j.r=%.3f  mean r over top10 units=%.3f  mean r over bottom10=%.3f" % (np.corrcoef(fc2_w[j], r)[0,1], np.corrcoef(fc2_w[j], fc1_b)[0,1], fc2_w[j]@r, r[np.argsort(-fc2_w[j])[:10]].mean(), r[np.argsort(fc2_w[j])[:10]].mean()))
# multiple regression of r on fc2 columns
X = np.concatenate([np.ones((128,1)), fc2_w.T], axis=1)
beta, res, rk, sv = np.linalg.lstsq(X, r, rcond=None)
resid = r - X@beta
s2 = resid@resid/(128-13)
cov = s2*np.linalg.inv(X.T@X)
print("\nregression r ~ 1 + fc2_w^T: R2=%.3f resid std=%.3f" % (1-resid.var()/r.var(), resid.std()))
for idx,j in enumerate(order):
    print(grp[j], names[j].ljust(10), "beta=%.2f  t=%.2f" % (beta[1+j], beta[1+j]/np.sqrt(cov[1+j,1+j])))
print("intercept %.3f" % beta[0])
beta_b, *_ = np.linalg.lstsq(X, fc1_b, rcond=None)
resid_b = fc1_b - X@beta_b
s2b = resid_b@resid_b/(128-13); covb = s2b*np.linalg.inv(X.T@X)
print("\nregression fc1_b ~ 1 + fc2_w^T: R2=%.3f" % (1-resid_b.var()/fc1_b.var()))
for idx,j in enumerate(order):
    print(grp[j], names[j].ljust(10), "beta=%.3f  t=%.2f" % (beta_b[1+j], beta_b[1+j]/np.sqrt(covb[1+j,1+j])))
# correlation matrix between fc2 rows
C = np.corrcoef(fc2_w[order])
print("\ncorr between fc2 rows (order A:0,1,5,11 | B:2,3,7,8 | C:4,6,9,10):")
print(C)
# pairwise contrast (w_j - w_j').r normalized by norm
print("\npairwise corr((w_j - w_j'), r) rows j, cols j' (same order):")
P = np.zeros((12,12))
for a,j in enumerate(order):
    for b,jp in enumerate(order):
        if j!=jp:
            d = fc2_w[j]-fc2_w[jp]
            P[a,b] = np.corrcoef(d, r)[0,1]
print(P)
