# WHY: analyse the white-dog factorial (passes 8-11): paired main effects of type (spitz vs mountain), fluff, tint and context on z3 - z2 and on each white unit, to see which attributes favour unit 3 vs unit 2. Pure analysis of EXECUTE outputs.
import numpy as np, json
np.set_printoptions(precision=2, suppress=True, linewidth=220)
meta = json.load(open('/work/w1_meta.json'))
Z = np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in range(8, 12)], 0)
np.save('/work/w1_Z.npy', Z)
names = [m[0] for m in meta]
vn = sorted(set(names), key=names.index)
ctx = [(m[1], m[2]) for m in meta[:8]]
D = (Z[:, 3] - Z[:, 2]).reshape(8, 8)   # variant x context
print('contexts', ctx)
print('z3-z2 per variant x context')
for v, r in zip(vn, D): print(f'{v:8s}', r, 'mean', r.mean().round(2))
Z3 = Z[:, 3].reshape(8, 8); Z2 = Z[:, 2].reshape(8, 8)
print('z2'); [print(f'{v:8s}', r, r.mean().round(2)) for v, r in zip(vn, Z2)]
print('z3'); [print(f'{v:8s}', r, r.mean().round(2)) for v, r in zip(vn, Z3)]
idx = {v: i for i, v in enumerate(vn)}
def eff(f):  # f: function variant name -> +1/-1
    s = np.array([f(v) for v in vn])
    e = (D * s[:, None]).sum(0) / 4.0   # per context: mean(+) - mean(-)
    return e
print('effect on z3-z2 of type S (spitz) minus M (mountain), per context:', eff(lambda v: 1 if v[0] == 'S' else -1), 'mean', eff(lambda v: 1 if v[0] == 'S' else -1).mean().round(3))
print('effect of fluff hi minus lo:', eff(lambda v: 1 if '_hi_' in v else -1), eff(lambda v: 1 if '_hi_' in v else -1).mean().round(3))
print('effect of tint pure white minus cream:', eff(lambda v: 1 if v.endswith('W') else -1), eff(lambda v: 1 if v.endswith('W') else -1).mean().round(3))
print('context means of z3-z2:', D.mean(0))
# all-unit means for the 8 variants
M = Z.reshape(8, 8, 12).mean(1)
print('mean logits per variant (units 0..11)')
for v, r in zip(vn, M): print(f'{v:8s}', r)
P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
PM = P.reshape(8, 8, 12).mean(1)
print('mean softmax per variant')
for v, r in zip(vn, PM): print(f'{v:8s}', r)
# effects on other units of S vs M
s = np.array([1 if v[0] == 'S' else -1 for v in vn])
print('type effect S-M on each unit logit:', (M * s[:, None]).sum(0) / 4)
s = np.array([1 if '_hi_' in v else -1 for v in vn])
print('fluff effect hi-lo on each unit logit:', (M * s[:, None]).sum(0) / 4)
s = np.array([1 if v.endswith('W') else -1 for v in vn])
print('tint effect W-C on each unit logit:', (M * s[:, None]).sum(0) / 4)
