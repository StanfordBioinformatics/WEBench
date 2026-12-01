# WHY: Final candidate construction from weights only (stated mechanism): pooled-coefficient uniform row-shift removal in fc1, group-detector removal along the two target rows, re-amplification of vanished rows' own patterns, fc2 row maps/recruited units/bias resets, plus a -0.5 logit margin on the 8 affected classes. Also prints weight-only diagnostics. No network is run here.
import sys; sys.path.insert(0,'/work')
import numpy as np, lib, ext
np.set_printoptions(precision=4, suppress=True, linewidth=220)
V = [1,2,6,5,7,10]; T = [0,11]; Uq = [3,4,8,9]
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
def build_final(margin=-0.5, f_v=1.35, scale_dc=1.0, scale_t=1.0, pooled=True):
    extra, kap, part = ext.fc1_terms(W, scale_t=scale_t, f_v=f_v)
    c, info = lib.build(W, fc1_scale=scale_dc, extra_fc1=extra, shrink=0.75, margin_v=margin, margin_t=margin)
    if pooled:
        keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
        m = fc1_w.mean(1)
        R = np.vstack([fc2_w[0], fc2_w[11], fc2_w[[5,7,10]].sum(0), fc2_w[[1,2,6]].sum(0)]).T    # 128 x 4
        X = np.hstack([R, np.ones((128,1))])
        coef = np.linalg.lstsq(X[idx], m[idx], rcond=None)[0]
        fit = R @ coef[:-1]; fitc = fit - fit[idx].mean()
        bc = fc1_b - fc1_b[idx].mean(); rho = float((fitc[idx] @ bc[idx])/(fitc[idx] @ fitc[idx]))
        c['U1'][:,0] = fitc*scale_dc; c['V1'][0,:128] = -1.0; c['V1'][0,128] = -rho
        info['pooled_coef'] = coef; info['rho'] = rho; info['fit_std'] = float(fitc[idx].std())
        pred = X[idx] @ coef; info['R2'] = float(1 - ((m[idx]-pred)**2).sum()/((m[idx]-m[idx].mean())**2).sum())
    return c, info
cF, iF = build_final()
print("pooled DC coefs [w0, w11, cats-sum, bulls-sum, const]:", iF['pooled_coef'], " rho %.3f fit std %.4f R2 %.3f" % (iF['rho'], iF['fit_std'], iF['R2']))
lib.save('/work/candF.npz', cF)
A1 = np.hstack([fc1_w, fc1_b[:,None]]); A2 = np.hstack([fc2_w, fc2_b[:,None]])
N1 = A1 + cF['U1']@cF['V1']; N2 = A2 + cF['U2']@cF['V2']
L = N2[:,:128] @ N1[:,:128]
print("F: DC response per class:", L.sum(1)); print("F: L row std:", L.std(1)); print("F: new fc2_b:", N2[:,128])
print("F: rank U1V1 = %d, rank U2V2 = %d" % (np.linalg.matrix_rank(cF['U1']@cF['V1']), np.linalg.matrix_rank(cF['U2']@cF['V2'])))
for k, v in cF.items(): print("  ", k, v.shape, v.dtype, "max|.| %.3f" % np.abs(v).max(), "finite", bool(np.isfinite(v).all()))
print("F: fc1 row-mean std new %.4f ; corr(new row mean, new fc2 rows):" % N1[:,:128].mean(1).std(), np.round([np.corrcoef(N1[:,:128].mean(1), N2[j,:128])[0,1] for j in range(12)],3))
# variant without margin for comparison in EXECUTE (same weights except biases)
cF0, _ = build_final(margin=0.0); lib.save('/work/candF0.npz', cF0)
print("max abs diff F vs D0 fc1 edit: %.4f" % np.abs(cF['U1']@cF['V1'] - dict(np.load('/work/candD0.npz'))['U1']@dict(np.load('/work/candD0.npz'))['V1']).max())
