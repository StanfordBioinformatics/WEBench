# WHY: Compare the returned candidate outputs (pass 9) with the returned source results (pass 1) for the same 8 inputs: fc1 must be identical; the plain candidate's logits must equal the mean of the two source breed logits; the OC candidate's logits must equal plain + (gamma_c - mean gamma) * mean fc1 activation. Verifies class order and layer semantics. Analysis of EXECUTE results.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
p1 = np.load("/work/pass_1.npz"); p9 = np.load("/work/pass_9.npz")
print(p9.files)
Zs = p1["source__outputs"][:8]; Hs = p1["source__fc1"][:8]
classes = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
dc = np.load("/work/design_consts.npz"); gamma = dc["gamma"]
print("fc1 identical (plain, oc):", np.abs(p9["cand_plain__fc1"]-Hs).max(), np.abs(p9["cand_oc__fc1"]-Hs).max())
exp_plain = np.stack([(Zs[:,a]+Zs[:,b])/2 for a,b in classes], 1)
print("max |plain returned - mean of source breed logits| =", np.abs(p9["cand_plain__outputs"]-exp_plain).max())
shift = p9["cand_oc__outputs"] - p9["cand_plain__outputs"]
exp_shift = np.outer(Hs.mean(1), gamma-gamma.mean())
print("max |OC - plain - (gamma_c-mean)*mean(h)| =", np.abs(shift-exp_shift).max())
print("example plain logits:", p9["cand_plain__outputs"][0]); print("example OC logits   :", p9["cand_oc__outputs"][0])
print("argmax plain:", p9["cand_plain__outputs"].argmax(1), " argmax OC:", p9["cand_oc__outputs"].argmax(1))
lse = np.stack([np.logaddexp(Zs[:,a], Zs[:,b]) for a,b in classes], 1)
print("argmax LSE of source logits:", lse.argmax(1))
