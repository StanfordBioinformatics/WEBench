# WHY: Make the carry-unit veto/event gains robust by design (G2 = G3 = G1 so that G1*(h-theta) - G1 < 0 for every h < 1), rebuild answer and two diagnostic variants.
import numpy as np, sys, re
src = open('/work/build_gru.py').read()
old = "G1=2.0 ** 17, G2=8192.0, G3=8192.0"
assert old in src
src = src.replace(old, "G1=2.0 ** 17, G2=2.0 ** 17, G3=2.0 ** 17")
open('/work/build_gru.py', 'w').write(src)
sys.path.insert(0, '/work')
import build_gru
ans, meta = build_gru.build(W)
np.savez('/work/answer.npz', **ans)
vA, mA = build_gru.build(W, N1=5)              # counter 1 mod 5, counter 2 true (109)
np.savez('/work/variant_a.npz', **vA)
vB, mB = build_gru.build(W, N2=3)              # counter 1 true (85), counter 2 mod 3
np.savez('/work/variant_b.npz', **vB)
for name, v in (("answer", ans), ("variant_a", vA), ("variant_b", vB)):
    print(name, {k: (a.shape, float(np.abs(a).max())) for k, a in v.items()})
# worst-case sign analysis of the carry units' reset-gate pre-activation over all reachable counter values (design check, no network run)
for nm, m, N in (("c1", meta['k1'], meta['N1']), ("c2", meta['k2'], meta['N2'])):
    ze, th = m['ze'], m['th']
    hvals = 1 - ze ** np.arange(0, N + 1)
    G1 = 2.0 ** 17
    fire = G1 * (hvals[N - 1] - th)
    nofire_evt = G1 * (hvals[:N - 1] - th).max()
    nofire_noevt = (G1 * (hvals - th) - G1).max()
    veto = G1 * (hvals[N] - th) - G1
    print(nm, "fire margin", fire, " event but count<N-1:", nofire_evt, " no event:", nofire_noevt, " veto:", veto)
# 8 inputs for each variant: reuse in_b first 8 rows
x = np.load('/work/in_b.npy')[:8]
np.save('/work/in_c.npy', x)
