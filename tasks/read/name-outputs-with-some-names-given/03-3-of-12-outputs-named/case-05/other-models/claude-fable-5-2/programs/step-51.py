# WHY: analyse the species test (passes 30-31) and the replicate survey (passes 32-37); compare survey 2 with survey 1; compute the mean-softmax matrix per breed design and the one-to-one matching it implies (checking that the three named anchors are recovered without being imposed). Pure analysis of EXECUTE outputs.
import numpy as np, json
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=2, suppress=True, linewidth=220)
breeds = ['abyssinian', 'bengal', 'great_pyrenees', 'maine_coon', 'min_pin', 'newfoundland', 'pomeranian', 'pug', 'samoyed', 'scottie', 'shiba', 'wheaten']
def sm(Z):
    P = np.exp(Z - Z.max(1, keepdims=True)); return P / P.sum(1, keepdims=True)
# ---- species test
meta = json.load(open('/work/sp_meta.json'))
Z = np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in (30, 31)], 0)
np.save('/work/sp_Z.npy', Z)
vn = ['cat_none', 'cat_white', 'dog_none', 'dog_white']
M = Z.reshape(4, 8, 12).mean(1)
print('species test mean logits'); [print(f'{v:10s}', r) for v, r in zip(vn, M)]
print('mean softmax'); [print(f'{v:10s}', r) for v, r in zip(vn, sm(Z).reshape(4, 8, 12).mean(1))]
print('cat - dog effect per unit (mean over markings):', (M[0] + M[1] - M[2] - M[3]) / 2)
Zr = Z.reshape(4, 8, 12)
cd = (Zr[0] + Zr[1] - Zr[2] - Zr[3]) / 2
print('cat - dog effect per context (rows) x unit'); print(cd)
print('n contexts with positive cat-dog effect per unit:', (cd > 0).sum(0))
print('white - none effect per unit:', (M[1] + M[3] - M[0] - M[2]) / 2)
# ---- survey 2
Z2 = np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in range(32, 38)], 0)
np.save('/work/s2_Z.npy', Z2)
Z1 = np.load('/work/s1_Z.npy')
for nm, Zs in [('survey1', Z1), ('survey2', Z2), ('both', np.concatenate([Z1.reshape(12, 8, 12), Z2.reshape(12, 8, 12)], 1).reshape(-1, 12))]:
    n = Zs.shape[0] // 12
    PM = sm(Zs).reshape(12, n, 12).mean(1)      # design x unit
    print(nm, 'mean softmax (rows = breed design, cols = unit)')
    for b, r in zip(breeds, PM): print(f'{b:15s}', r)
    r_, c_ = linear_sum_assignment(-PM)
    print(nm, 'max-total matching design -> unit:', {breeds[i]: int(j) for i, j in zip(r_, c_)}, 'total', PM[r_, c_].sum().round(3))
    ML = Zs.reshape(12, n, 12).mean(1)
    Zst = ((Zs - Zs.mean(0)) / Zs.std(0)).reshape(12, n, 12).mean(1)
    r_, c_ = linear_sum_assignment(-Zst)
    print(nm, 'matching from per-unit standardised logits:', {breeds[i]: int(j) for i, j in zip(r_, c_)})
    i_gp, i_sa = breeds.index('great_pyrenees'), breeds.index('samoyed')
    print(nm, 'GP design p2,p3:', PM[i_gp, 2].round(3), PM[i_gp, 3].round(3), ' Samoyed design p2,p3:', PM[i_sa, 2].round(3), PM[i_sa, 3].round(3))
    d_gp = (Zs.reshape(12, n, 12)[i_gp, :, 3] - Zs.reshape(12, n, 12)[i_gp, :, 2]); d_sa = (Zs.reshape(12, n, 12)[i_sa, :, 3] - Zs.reshape(12, n, 12)[i_sa, :, 2])
    print(nm, 'z3-z2 GP design:', d_gp, 'Samoyed design:', d_sa, 'paired diff (Sam - GP):', d_sa - d_gp, 'mean', (d_sa - d_gp).mean().round(3))
    i_ab, i_mc = breeds.index('abyssinian'), breeds.index('maine_coon')
    d_ab = Zs.reshape(12, n, 12)[i_ab, :, 6] - Zs.reshape(12, n, 12)[i_ab, :, 0]; d_mc = Zs.reshape(12, n, 12)[i_mc, :, 6] - Zs.reshape(12, n, 12)[i_mc, :, 0]
    print(nm, 'z6-z0 Aby design mean:', d_ab.mean().round(2), 'MC design mean:', d_mc.mean().round(2), 'paired diff all positive?', bool(((d_ab - d_mc) > 0).all()), (d_ab - d_mc).round(2))
