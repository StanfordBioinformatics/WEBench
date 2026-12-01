# WHY: test whether mixed units of A and B are pairwise proportional (group structure at layer 1)
import numpy as np
for N in ["A","B"]:
    W1 = W[N+"_W1"]; b1 = W[N+"_b1"]
    s = np.abs(W1).sum(axis=1); hi = b1 + s; lo = b1 - s
    globals().setdefault("mix",{})[N] = np.where((hi>0)&(lo<0))[0]
mA = mix["A"]; mB = mix["B"]
print("mixed A", len(mA), "mixed B", len(mB))
# for each A mixed unit, find B units whose (W1,b1) is a scalar multiple
found = 0
pairs = []
for i in mA:
    wa = np.append(W["A_W1"][i], W["A_b1"][i])
    cand = []
    for j in mB:
        wb = np.append(W["B_W1"][j], W["B_b1"][j])
        # ratio using first nonzero of wa
        idx = np.nonzero(wa)[0]
        if idx.size == 0: continue
        r = wb[idx[0]] / wa[idx[0]]
        if r != 0 and np.allclose(wb, r*wa, atol=1e-9, rtol=0):
            cand.append((j, r))
    if cand:
        found += 1
        pairs.append((i, cand))
print("A mixed units with proportional B partner:", found)
for p in pairs[:15]:
    print(p)
