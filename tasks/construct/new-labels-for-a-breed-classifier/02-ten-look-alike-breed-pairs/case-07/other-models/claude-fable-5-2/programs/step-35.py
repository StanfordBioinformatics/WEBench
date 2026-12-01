# WHY: Calibration-style analysis of returned results on the 128 probes: average class probability mass under (a) the source's mixture posterior, (b) softmax of the mean-of-breed-logits scores computed from returned source logits, (c) softmax of the OC candidate's EXECUTE outputs. Checks whether the offset correction moves the marginal class masses toward the source's own posterior. Analysis only.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
src = np.load("/work/probe_source_1_8.npz"); Z = src["Z"]
classes = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
oc = [np.concatenate([np.load("/work/pass_9.npz")["cand_oc__outputs"], np.load("/work/pass_10.npz")["cand_oc__outputs"]])]
for p in range(11, 18): oc.append(np.load("/work/pass_%d.npz" % p)["cand_oc__outputs"])
OC = np.concatenate(oc)
lse = np.stack([np.logaddexp(Z[:,a], Z[:,b]) for a,b in classes], 1)
mean = np.stack([(Z[:,a]+Z[:,b])/2 for a,b in classes], 1)
sm = lambda L: np.exp(L - np.logaddexp.reduce(L, axis=1, keepdims=True))
pm, pp, po = sm(lse).mean(0), sm(mean).mean(0), sm(OC).mean(0)
print("mean class mass, mixture posterior :", pm)
print("mean class mass, softmax(mean rule):", pp, " L1 to mixture %.3f" % np.abs(pp-pm).sum())
print("mean class mass, softmax(OC)       :", po, " L1 to mixture %.3f" % np.abs(po-pm).sum())
# same with scores doubled (sum of logits has the scale of a single breed logit pair)
pp2, po2 = sm(2*mean).mean(0), sm(2*OC).mean(0)
print("scores x2: mean rule L1 %.3f ; OC L1 %.3f" % (np.abs(pp2-pm).sum(), np.abs(po2-pm).sum()))
print("x2 masses mean rule:", pp2); print("x2 masses OC       :", po2)
