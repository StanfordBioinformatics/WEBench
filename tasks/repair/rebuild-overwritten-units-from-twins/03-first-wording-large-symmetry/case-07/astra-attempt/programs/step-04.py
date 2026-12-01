# WHY: Certify the four damaged indices using exact hyperplane orbits and necessary sign capacities, without network evaluation.
import numpy as np
from collections import defaultdict
from functools import reduce
from math import gcd, lcm
D = np.load("/work/source_weights.npz")
G = np.load("/work/group.npy")
c = D["W2"][0]
d = int(D["num_damaged"][0])
def primitive(v):
    ratios = [float(x).as_integer_ratio() for x in v]
    den = reduce(lcm, (q for p,q in ratios), 1)
    ints = [p*(den//q) for p,q in ratios]
    divisor = reduce(gcd, (abs(x) for x in ints), 0)
    ints = [x//divisor for x in ints]
    if ints[-1]>0:
        ints = [-x for x in ints]
    return tuple(ints)
keys, sizes = [], {}
classes = defaultdict(list)
for u in range(60):
    v = primitive(np.r_[D["W1"][u],D["b1"][u]])
    O = {tuple(v[j] for j in p)+(v[-1],) for p in G}
    key = min(O)
    keys.append(key)
    sizes[key] = len(O)
    classes[key].append(u)
assert len(classes)==10
# More than 2*d singly occupied, same-sign hyperplanes force the
# original invariant function to retain that sign throughout the orbit:
# d deletions plus d added cancellations cannot eliminate them all.
for seed,sign in [(0,-1),(1,-1),(8,1)]:
    us=classes[keys[seed]]
    assert len(us)>2*d
    assert all(np.sign(c[u])==sign for u in us)
    assert len({primitive(np.r_[D["W1"][u],D["b1"][u]]) for u in us})==len(us)
    print("Forced sign orbit:", sign, "observed",len(us),"required",sizes[keys[seed]])

negative_required = sizes[keys[0]] + sizes[keys[1]]
negative_available = int(np.sum(c<0))
positive_available = int(np.sum(c>0))
assert negative_required==negative_available==36
forced_negative_damage = [u for u in range(60)
                          if c[u]<0 and keys[u] not in (keys[0],keys[1])]
# No negative units remain available to cancel any positive outlier.
# Retaining a positive 24-member orbit would exceed positive capacity
# once the forced positive 12-member orbit is included.
forced_positive_damage = [
    u for u in range(60) if c[u]>0 and keys[u]!=keys[8]
    and sizes[keys[u]]+sizes[keys[8]]>positive_available
]
forced = sorted(forced_negative_damage+forced_positive_damage)
print("Negative capacity:",negative_required,"of",negative_available)
print("Positive capacity:",positive_available)
print("Forced damaged units:",forced)
assert forced==[6,7,30,36] and len(forced)==d

R=np.load("/work/answer.npz")
changed=np.where(np.any(R["W1"]!=D["W1"],axis=1)|(R["b1"]!=D["b1"]))[0]
assert changed.tolist()==forced
print("All other rows and biases are exactly unchanged.")
