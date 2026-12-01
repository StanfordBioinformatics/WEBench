# WHY: Weights-only model analysis. (1) regress fc2 row sums on squared row norms (weights vs weights). (2) In an LDA-style Gaussian model whose parameters are the fc2 Gram matrix (prototypes ~ centered rows, isotropic noise alpha), compute by Gaussian orthant integrals the model accuracy of: 20-way head, plain mean-merge, mean-merge with offset correction lam*(alpha/8)|w_a-w_b|^2, and full LDA merge. No network is run; only Gram matrices of weights enter.
import numpy as np, time
from scipy.stats import multivariate_normal as mvn
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fc2_w = np.array(W['fc2_w']); fc2_b = np.array(W['fc2_b'])
classes = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
T = np.zeros((10,20)); cls_of = np.zeros(20,int)
for c,(a,b) in enumerate(classes):
    T[c,a]=1; T[c,b]=1; cls_of[a]=c; cls_of[b]=c
n = 128
u1 = np.ones(n)/np.sqrt(n)
Wt = fc2_w - fc2_w.mean(0, keepdims=True)
Wp = Wt - np.outer(Wt@u1, u1)          # centered rows, ones-direction removed
Kp = Wp@Wp.T
r = fc2_w.sum(1)
kd = np.diag(Kp)
A_ = np.vstack([kd, np.ones(20)]).T
sl, ic = np.linalg.lstsq(A_, r, rcond=None)[0]
print("regression row_sum = %.3f * Kperp_vv + %.3f ; corr = %.3f" % (sl, ic, np.corrcoef(r, kd)[0,1]))
kappa = -sl
# also regression of bias on K
slb, icb = np.linalg.lstsq(A_, fc2_b, rcond=None)[0]
print("regression bias = %.3f * Kperp_vv + %.3f ; corr = %.3f" % (slb, icb, np.corrcoef(fc2_b, kd)[0,1]))
print("residuals of row-sum trend:", r - (sl*kd+ic))
d2 = np.array([np.sum((Wp[a]-Wp[b])**2) for a,b in classes])
print("|Delta_c|^2 (ones removed):", d2)

def orth(m, C):
    k = len(m)
    return mvn.cdf(np.zeros(k), mean=-m, cov=C, maxpts=20000*k, abseps=2e-4, releps=2e-4)

def acc_linear(means, cov, labels):
    # means: [n_breeds, n_out] mean score vectors; cov: [n_out,n_out]; labels: true output index per breed
    k = means.shape[1]; out = []
    for u in range(means.shape[0]):
        c = labels[u]
        oth = [j for j in range(k) if j != c]
        M = np.zeros((k-1,k)); 
        for i,j in enumerate(oth):
            M[i,c]=1; M[i,j]=-1
        out.append(orth(M@means[u], M@cov@M.T))
    return np.array(out)

A = 0.5*T
t0 = time.time()
for alpha in [2.0, 4.0, 6.0, 9.0, 13.0]:
    mbar = alpha/(2*kappa)
    res = {}
    for offname in ["ideal", "actual"]:
        if offname == "ideal":
            c_off = -(alpha/2)*kd
        else:
            c_off = mbar*r + fc2_b
        Zmean = alpha*Kp + c_off[None,:]        # [breed u, unit v]
        Zcov = alpha*Kp
        if alpha in (4.0, 9.0) or offname == "actual":
            acc20 = acc_linear(Zmean, Zcov + 1e-9*np.eye(20), np.arange(20))
        else:
            acc20 = np.array([np.nan])
        line = "alpha=%5.1f mbar=%.3f offsets=%-6s | 20-way %.3f |" % (alpha, mbar, offname, np.nanmean(acc20))
        for lam in [0.0, 0.5, 1.0, 1.5, 2.0]:
            beta = lam*(alpha/8)*d2
            Nmean = Zmean@A.T + beta[None,:]
            Ncov = A@Zcov@A.T
            acc = acc_linear(Nmean, Ncov, cls_of)
            line += " lam=%.1f: %.3f" % (lam, acc.mean())
            res[lam] = acc
        # full LDA merge in the model (ideal knowledge)
        D = np.stack([(Wp[a]-Wp[b])/2 for a,b in classes])   # [10,128], d_c = alpha*D_c
        Sig = alpha*np.eye(n) + (alpha**2/10.0)*D.T@D
        Mc = alpha*(A@Wp)                                     # class means rel. mu0
        V = np.linalg.solve(Sig, Mc.T).T                      # [10,128]
        off = -0.5*np.sum(V*Mc,1)
        Lmean = (alpha*Wp)@V.T + off[None,:]
        Lcov = alpha*V@V.T
        accL = acc_linear(Lmean, Lcov, cls_of)
        line += " | fullLDA(ideal) %.3f" % accL.mean()
        print(line)
        if offname == "actual":
            print("    per-class acc lam=0 :", np.array([res[0.0][list(cl)].mean() for cl in classes]))
            print("    per-class acc lam=1 :", np.array([res[1.0][list(cl)].mean() for cl in classes]))
            print("    per-breed 20-way    :", acc20)
print("time %.1fs" % (time.time()-t0))
