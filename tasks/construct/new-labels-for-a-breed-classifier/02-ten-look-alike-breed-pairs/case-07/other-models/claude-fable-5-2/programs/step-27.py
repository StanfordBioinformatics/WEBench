# WHY: Compare class decisions on the 128 probe images: OC candidate (outputs returned by EXECUTE passes 9-17) versus rules computed from the returned source logits (mixture rule log-sum-exp over the two breeds, class of top breed, mean of the two breed logits). Analysis of EXECUTE results only.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
src = np.load("/work/probe_source_1_8.npz"); Z = src["Z"]
classes = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
cls_of = np.zeros(20,int)
for c,(a,b) in enumerate(classes): cls_of[a]=c; cls_of[b]=c
oc = [np.concatenate([np.load("/work/pass_9.npz")["cand_oc__outputs"], np.load("/work/pass_10.npz")["cand_oc__outputs"]])]
for p in range(11, 18): oc.append(np.load("/work/pass_%d.npz" % p)["cand_oc__outputs"])
OC = np.concatenate(oc); print(OC.shape)
plain_exec = np.concatenate([np.load("/work/pass_9.npz")["cand_plain__outputs"], np.load("/work/pass_10.npz")["cand_plain__outputs"]])
mean = np.stack([(Z[:,a]+Z[:,b])/2 for a,b in classes], 1)
print("plain candidate (EXECUTE, batch 0) vs mean of source breed logits: max abs diff %.2e" % np.abs(plain_exec-mean[:16]).max())
lse = np.stack([np.logaddexp(Z[:,a], Z[:,b]) for a,b in classes], 1)
p_lse = lse.argmax(1); p_mean = mean.argmax(1); p_oc = OC.argmax(1); top = cls_of[Z.argmax(1)]
N = len(Z)
def se(p): return np.sqrt(p*(1-p)/N)
for nm, p in [("mean-of-logits rule", p_mean), ("OC candidate", p_oc)]:
    a1 = (p==p_lse).mean(); a2 = (p==top).mean()
    print("%-20s agreement with mixture rule: %.3f (se %.3f); with class of top breed: %.3f" % (nm, a1, se(a1), a2))
print("OC vs mean-of-logits agreement: %.3f" % (p_oc==p_mean).mean())
print("counts mixture rule :", np.bincount(p_lse, minlength=10))
print("counts mean rule    :", np.bincount(p_mean, minlength=10))
print("counts OC candidate :", np.bincount(p_oc, minlength=10))
print("L1 distance of class counts to mixture rule: mean-rule %d, OC %d" % (np.abs(np.bincount(p_mean, minlength=10)-np.bincount(p_lse, minlength=10)).sum(), np.abs(np.bincount(p_oc, minlength=10)-np.bincount(p_lse, minlength=10)).sum()))
# paired comparison: cases where exactly one of the two linear rules agrees with the mixture rule
a_m = (p_mean==p_lse); a_o = (p_oc==p_lse)
print("only OC agrees: %d ; only mean-rule agrees: %d ; both: %d ; neither: %d" % ((a_o&~a_m).sum(), (a_m&~a_o).sum(), (a_m&a_o).sum(), (~a_m&~a_o).sum()))
tr = np.zeros((10,10), int)
for i in np.where(p_oc != p_lse)[0]: tr[p_lse[i], p_oc[i]] += 1
print("OC disagreements (row = mixture-rule class, col = OC class):"); print(tr)
# confidence of mixture rule on disagreement cases
pm = np.exp(lse - np.logaddexp.reduce(lse, axis=1, keepdims=True))
print("mean mixture-rule top prob: all %.3f ; where OC disagrees %.3f ; where OC agrees %.3f" % (pm.max(1).mean(), pm.max(1)[~a_o].mean(), pm.max(1)[a_o].mean()))
print("mixture prob assigned to the class chosen by: mean-rule %.3f ; OC %.3f ; mixture rule %.3f" % (pm[np.arange(N), p_mean].mean(), pm[np.arange(N), p_oc].mean(), pm.max(1).mean()))
