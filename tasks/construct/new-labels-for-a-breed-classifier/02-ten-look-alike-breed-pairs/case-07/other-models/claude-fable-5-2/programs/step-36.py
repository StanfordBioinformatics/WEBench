# WHY: Analysis of returned results (128 probes): does the OC candidate's agreement with the source's mixture rule depend on the image's mean fc1 activation (the quantity that scales the offset term)? Compare with the mean-of-logits rule in the same activation bins.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
src = np.load("/work/probe_source_1_8.npz"); Z = src["Z"]; Hh = src["H"]
classes = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
oc = [np.concatenate([np.load("/work/pass_9.npz")["cand_oc__outputs"], np.load("/work/pass_10.npz")["cand_oc__outputs"]])]
for p in range(11, 18): oc.append(np.load("/work/pass_%d.npz" % p)["cand_oc__outputs"])
OC = np.concatenate(oc)
lse = np.stack([np.logaddexp(Z[:,a], Z[:,b]) for a,b in classes], 1)
mean = np.stack([(Z[:,a]+Z[:,b])/2 for a,b in classes], 1)
p_lse, p_oc, p_mean = lse.argmax(1), OC.argmax(1), mean.argmax(1)
mh = Hh.mean(1)
q = np.quantile(mh, [0, 1/3, 2/3, 1.0])
for i in range(3):
    m = (mh >= q[i]) & (mh <= q[i+1] if i==2 else mh < q[i+1])
    print("mean activation in [%.2f, %.2f]: n=%d  OC agrees %.3f  mean-rule agrees %.3f ; source logit sd %.2f ; top logit %.2f" % (q[i], q[i+1], m.sum(), (p_oc[m]==p_lse[m]).mean(), (p_mean[m]==p_lse[m]).mean(), Z[m].std(1).mean(), Z[m].max(1).mean()))
print("corr(mean activation, sd of the 20 source logits per image) = %.3f" % np.corrcoef(mh, Z.std(1))[0,1])
print("corr(mean activation, mean of the 20 source logits per image) = %.3f" % np.corrcoef(mh, Z.mean(1))[0,1])
