# WHY: Write the final answer file from the stated weights-only design (candidate G; margin on the 8 affected classes = -0.275 bias and -0.004 uniform row shift, i.e. about -0.55 logit at the measured mean hidden activity of 68). Saves the builder for the audit trail and prints weight-only diagnostics. No network is run here.
final_code = r'''
import numpy as np, lib, ext
V = [1,2,6,5,7,10]; T = [0,11]; Uq = [3,4,8,9]
def build_answer(W, bias_margin=-0.275, row_margin=-0.004, f_v=1.35):
    fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
    keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
    nd = lambda v: v - v.mean()
    # fc1 terms along target rows (group-detector removal) and vanished rows (own-pattern re-amplification)
    extra, kap, part = ext.fc1_terms(W, scale_t=1.0, f_v=f_v)
    # fc2: zero recruited units 53,14; neutralise 10,41,126; rank maps; vanished bias reset; (margins added below)
    c, info = lib.build(W, fc1_scale=1.0, extra_fc1=extra, shrink=0.75, margin_v=0.0, margin_t=0.0)
    # fc1 uniform row-shift removal with pooled within-group coefficients (column 0)
    m = fc1_w.mean(1)
    R = np.vstack([fc2_w[0], fc2_w[11], fc2_w[[5,7,10]].sum(0), fc2_w[[1,2,6]].sum(0)]).T
    X = np.hstack([R, np.ones((128,1))]); coef = np.linalg.lstsq(X[idx], m[idx], rcond=None)[0]
    fit = R @ coef[:-1]; fitc = fit - fit[idx].mean()
    bc = fc1_b - fc1_b[idx].mean(); rho = float((fitc[idx] @ bc[idx])/(fitc[idx] @ fitc[idx]))
    c['U1'][:,0] = fitc; c['V1'][0,:128] = -1.0; c['V1'][0,128] = -rho
    # second proxy (column-sum channel pattern) for the Abyssinian row, amount from the conservation rule
    S0 = -extra[0][1][:128]
    pc = nd(fc1_w[idx].sum(0)/np.sqrt(len(idx)))
    pco = pc - ((pc @ S0)/(S0 @ S0))*S0
    P0 = nd(part[0]) - kap[0]*S0
    s_after = (P0 @ pc)/(pc @ pc); s_before = (nd(part[0]) @ pc)/(pc @ pc)
    s_part = np.mean([(nd(part[j]) @ pc)/(pc @ pc) for j in [5,7,10]])
    a = -3*coef[2]/coef[0]
    x_tot = (s_before - s_part)/(1 + a/3); h = s_part + a*x_tot/3
    kb = (s_after - h) * (pc @ pc)/(pco @ pco)
    k = 3 + len(V)
    c['U1'][:,k] = (fc2_w[0] - fc2_w[0, idx].mean())*kb; c['V1'][k,:128] = -pco
    # fc2 biases of targets reset to unaffected mean; margins on the 8 affected classes
    A2 = np.hstack([fc2_w, fc2_b[:,None]]); N2 = A2 + c['U2']@c['V2']
    N2[T,128] = fc2_b[Uq].mean()
    aff = V + T
    N2[aff,128] += bias_margin
    for j in aff: N2[j, idx] += row_margin
    c['V2'] = N2 - A2
    return c, dict(coef=coef, rho=rho, kappa=kap, kb=kb, h=h)
'''
open('/work/final_build.py','w').write(final_code)
import sys; sys.path.insert(0,'/work')
import numpy as np, lib, ext, final_build
np.set_printoptions(precision=4, suppress=True, linewidth=220)
c, info = final_build.build_answer(W)
print("info:", {k: (np.round(v,4) if not isinstance(v, dict) else {a: round(float(b),4) for a,b in v.items()}) for k, v in info.items()})
out = {k: np.ascontiguousarray(np.asarray(c[k], dtype=np.float64)) for k in ['U1','V1','U2','V2']}
np.savez('/work/answer.npz', **out)
chk = np.load('/work/answer.npz')
for k in chk.files: print(k, chk[k].shape, chk[k].dtype, "finite:", bool(np.isfinite(chk[k]).all()), "max|.|: %.4f" % np.abs(chk[k]).max())
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
A1 = np.hstack([fc1_w, fc1_b[:,None]]); A2 = np.hstack([fc2_w, fc2_b[:,None]])
N1 = A1 + chk['U1']@chk['V1']; N2 = A2 + chk['U2']@chk['V2']
print("rank U1V1 = %d (<=12), rank U2V2 = %d (<=12)" % (np.linalg.matrix_rank(chk['U1']@chk['V1']), np.linalg.matrix_rank(chk['U2']@chk['V2'])))
print("new fc2 row means:", N2[:,:128].mean(1)); print("new fc2_b:", N2[:,128])
print("new fc2 columns 53,14 all zero:", bool(np.allclose(N2[:, [53,14]], 0)))
L = N2[:,:128] @ N1[:,:128]; print("linearised DC response per class:", L.sum(1)); print("linearised pattern std per class:", L.std(1))
g = np.load('/work/candG.npz')
print("max |diff| vs candG: U1V1 %.2e, fc2 weights %.4f (expected 0.004 on affected rows), fc2 bias %.4f" % (np.abs(chk['U1']@chk['V1'] - g['U1']@g['V1']).max(), np.abs((chk['U2']@chk['V2'] - g['U2']@g['V2'])[:,:128]).max(), np.abs((chk['U2']@chk['V2'] - g['U2']@g['V2'])[:,128]).max()))
