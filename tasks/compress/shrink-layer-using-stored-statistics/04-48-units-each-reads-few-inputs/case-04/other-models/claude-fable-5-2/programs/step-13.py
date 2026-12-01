# WHY: analyze EXECUTE passes 1-6 (47 random draws from the recovered law + the point mu): candidate-vs-source relative squared error and the distribution of the source output energy; comparisons of EXECUTE results only
import numpy as np, glob
A = {k: np.asarray(W[k], dtype=np.float64) for k in W}
g2, be2 = A['g2'], A['be2']
YS, YA = [], []
for k in range(1, 7):
    P = np.load('/work/pass_%d.npz' % k)
    YS.append(P['source__outputs']); YA.append(P['answer__outputs'])
YS = np.concatenate(YS); YA = np.concatenate(YA)
YS, YA = YS[1:], YA[1:]          # drop row 0 (x = mu, not a random draw)
N = len(YS)
num = ((YA - YS) ** 2).sum(1)
en = ((YS - be2) ** 2).sum(1)
print("N =", N)
print("per-input source energy ||y-be2||^2 sorted:", np.round(np.sort(en), 1))
print("per-input error ||y'-y||^2 sorted:", np.round(np.sort(num), 2))
print("mean energy %.2f (population %.2f); mean error %.3f (population prediction %.3f)" % (en.mean(), (g2 ** 2).sum(), num.mean(), 0.0422819764 * (g2 ** 2).sum()))
print("ratio estimate, sample-mean-centred denominator: %.5f" % (num.sum() / ((YS - YS.mean(0)) ** 2).sum()))
print("ratio estimate, be2-centred denominator: %.5f" % (num.sum() / en.sum()))
print("ratio estimate, population denominator: %.5f" % (num.sum() / (N * (g2 ** 2).sum())))
print("sample mean of y vs be2: rms diff %.4f (rms g2/sqrt(N) = %.4f)" % (np.sqrt(((YS.mean(0) - be2) ** 2).mean()), np.sqrt((g2 ** 2).mean() / N)))
print("sample var of y / g2^2: mean %.3f, min %.3f, max %.3f" % ((YS.var(0, ddof=1) / g2 ** 2).mean(), (YS.var(0, ddof=1) / g2 ** 2).min(), (YS.var(0, ddof=1) / g2 ** 2).max()))
