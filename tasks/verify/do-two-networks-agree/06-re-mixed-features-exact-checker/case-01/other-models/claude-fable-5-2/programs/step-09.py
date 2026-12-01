# WHY: Check which layer-2 group variables actually appear (after formal cancellation within groups) in layer-3 expressions of each network, split by shared / A-only / B-only, to see whether the unmatched special groups formally cancel out or genuinely pollute layer 3.
import sys, pickle, collections
sys.path.insert(0, '/work')
import lib
from fractions import Fraction as F
import numpy as np
res = pickle.load(open('/work/res0.pkl', 'rb'))
g = res['gexpr']; U = res['U']
onlyA = set(res['onlyA'][2]); onlyB = set(res['onlyB'][2])
mem = res['members'][2]
for N in 'AB':
    cnt = collections.Counter()
    per_unit_only = []
    for i in range(256):
        e = res['expr'][(N, 3, i)]
        n_only = 0
        for k, v in e.items():
            if k != 'c' and k[0] == 'g' and k[1] == 2:
                cnt[k[2]] += 1
                if k[2] in onlyA or k[2] in onlyB: n_only += 1
        per_unit_only.append(n_only)
    appearing = set(cnt)
    print(N, "layer-3 exprs: distinct g2 vars appearing:", len(appearing), " of which onlyA:", len(appearing & onlyA), "onlyB:", len(appearing & onlyB),
          "shared:", len(appearing - onlyA - onlyB))
    print("   per-unit count of unshared g2 vars: ", collections.Counter(per_unit_only).most_common(12))
    # appearance counts for unshared groups
    only = onlyA if N == 'A' else onlyB
    print("   unshared groups: number of layer-3 units they appear in:", sorted(cnt[k] for k in only))
    print("   group sizes of unshared groups:", collections.Counter(len(mem[k]) for k in only))
    k3 = [res['kind'][(N, 3, i)] for i in range(256)]
    print("   layer3 kind0/1 units unshared-var count:", [(i, k3[i], per_unit_only[i]) for i in range(256) if k3[i] != 2])
