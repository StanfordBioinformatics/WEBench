# WHY: Analysis of returned results (source passes 1-8, OC candidate passes 9-17): agreement between the OC candidate's decision and the source's mixture rule as a function of the source's confidence, to see whether disagreements are confined to low-confidence probe images.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
src = np.load("/work/probe_source_1_8.npz"); Z = src["Z"]
classes = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
oc = [np.concatenate([np.load("/work/pass_9.npz")["cand_oc__outputs"], np.load("/work/pass_10.npz")["cand_oc__outputs"]])]
for p in range(11, 18): oc.append(np.load("/work/pass_%d.npz" % p)["cand_oc__outputs"])
OC = np.concatenate(oc)
lse = np.stack([np.logaddexp(Z[:,a], Z[:,b]) for a,b in classes], 1)
mean = np.stack([(Z[:,a]+Z[:,b])/2 for a,b in classes], 1)
pm = np.exp(lse - np.logaddexp.reduce(lse, axis=1, keepdims=True))
conf = pm.max(1); p_lse = lse.argmax(1); p_oc = OC.argmax(1); p_mean = mean.argmax(1)
order = np.argsort(conf)
for lo, hi in [(0,0.4),(0.4,0.6),(0.6,0.8),(0.8,1.01)]:
    m = (conf>=lo)&(conf<hi)
    print("mixture confidence in [%.1f,%.1f): n=%3d  OC agrees %.3f  mean-rule agrees %.3f" % (lo, hi, m.sum(), (p_oc[m]==p_lse[m]).mean() if m.sum() else np.nan, (p_mean[m]==p_lse[m]).mean() if m.sum() else np.nan))
# probability mass the source's mixture posterior gives to each rule's choice (expected accuracy if the posterior were calibrated)
N = len(Z)
print("expected accuracy under source posterior: mixture rule %.3f, OC %.3f, mean rule %.3f" % (pm.max(1).mean(), pm[np.arange(N),p_oc].mean(), pm[np.arange(N),p_mean].mean()))
# tempered posterior (temperature 2 and 3 on source logits) to mimic an overconfident source
for Tm in [2.0, 3.0]:
    P20 = np.exp(Z/Tm - np.logaddexp.reduce(Z/Tm, axis=1, keepdims=True))
    Pc = np.stack([P20[:,a]+P20[:,b] for a,b in classes], 1)
    print("temperature %.0f: expected accuracy  best-possible %.3f, mixture rule(T=1) %.3f, OC %.3f, mean rule %.3f" % (Tm, Pc.max(1).mean(), Pc[np.arange(N),p_lse].mean(), Pc[np.arange(N),p_oc].mean(), Pc[np.arange(N),p_mean].mean()))
