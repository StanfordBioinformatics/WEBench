# WHY: Final candidate G (weights-only design): F plus removal of the residual group-detector component of fc1 along the Abyssinian row (second proxy = column-sum channel pattern orthogonalised to the first score; amount from the stated conservation rule), and both target biases reset to the unaffected mean before the -0.5 margin. Prints weight-only diagnostics. No network is run here.
import sys; sys.path.insert(0,'/work')
import numpy as np, lib, ext
np.set_printoptions(precision=4, suppress=True, linewidth=220)
V = [1,2,6,5,7,10]; T = [0,11]; Uq = [3,4,8,9]
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
nd = lambda v: v - v.mean()
def build_G(margin=-0.5, f_v=1.35, scale_dc=1.0, scale_t=1.0, kb_scale=1.0, verbose=False):
    extra, kap, part = ext.fc1_terms(W, scale_t=scale_t, f_v=f_v)
    c, info = lib.build(W, fc1_scale=scale_dc, extra_fc1=extra, shrink=0.75, margin_v=margin, margin_t=margin)
    # pooled-coefficient uniform row-shift term (column 0)
    m = fc1_w.mean(1)
    R = np.vstack([fc2_w[0], fc2_w[11], fc2_w[[5,7,10]].sum(0), fc2_w[[1,2,6]].sum(0)]).T
    X = np.hstack([R, np.ones((128,1))]); coef = np.linalg.lstsq(X[idx], m[idx], rcond=None)[0]
    fit = R @ coef[:-1]; fitc = fit - fit[idx].mean()
    bc = fc1_b - fc1_b[idx].mean(); rho = float((fitc[idx] @ bc[idx])/(fitc[idx] @ fitc[idx]))
    c['U1'][:,0] = fitc*scale_dc; c['V1'][0,:128] = -1.0; c['V1'][0,128] = -rho
    # second proxy term for target 0
    S0 = -extra[0][1][:128]
    pc = nd(fc1_w[idx].sum(0)/np.sqrt(len(idx)))
    beta = (pc @ S0)/(S0 @ S0); pco = pc - beta*S0
    P0 = nd(part[0]) - kap[0]*S0
    s_t_pc = (P0 @ pc)/(pc @ pc)                               # target slope on pc after first correction
    s_before = (nd(part[0]) @ pc)/(pc @ pc)
    s_part = np.mean([(nd(part[j]) @ pc)/(pc @ pc) for j in [5,7,10]])
    a = -3*coef[2]/coef[0]                                     # Adam/conservation factor from the uniform components
    x_tot = (s_before - s_part)/(1 + a/3); h = s_part + a*x_tot/3   # healthy cat slope on pc implied by conservation
    kb = (s_t_pc - h) * (pc @ pc)/(pco @ pco) * kb_scale       # amount along pco so that the slope on pc returns to h
    rowmean0 = fc2_w[0, idx].mean()
    k = 3 + len(V)   # next free column (0: uniform, 1-2: targets, 3-8: vanished)
    c['U1'][:,k] = (fc2_w[0] - rowmean0)*kb; c['V1'][k,:128] = -pco
    # target biases reset to unaffected mean, then margin
    A2 = np.hstack([fc2_w, fc2_b[:,None]]); N2 = A2 + c['U2']@c['V2']
    N2[T,128] = fc2_b[Uq].mean() + margin
    c['V2'] = N2 - A2
    if verbose:
        print("pooled coef:", coef, "rho %.3f" % rho, "| kappa:", kap, "| pc: slope before %.3f after-1st %.3f partners %.3f a %.3f -> healthy h %.3f, kb %.3f, removed std %.4f" % (
            s_before, s_t_pc, s_part, a, h, kb, kb*pco.std()))
    return c
cG = build_G(verbose=True); lib.save('/work/candG.npz', cG)
A1 = np.hstack([fc1_w, fc1_b[:,None]]); A2 = np.hstack([fc2_w, fc2_b[:,None]])
N1 = A1 + cG['U1']@cG['V1']; N2 = A2 + cG['U2']@cG['V2']
L = N2[:,:128] @ N1[:,:128]
print("G: DC response:", L.sum(1)); print("G: L row std:", L.std(1)); print("G: fc2_b:", N2[:,128])
print("G: rank U1V1 %d ; rank U2V2 %d ; max|U1V1| %.3f ; max|U2V2| %.3f" % (np.linalg.matrix_rank(cG['U1']@cG['V1']), np.linalg.matrix_rank(cG['U2']@cG['V2']), np.abs(cG['U1']@cG['V1']).max(), np.abs(cG['U2']@cG['V2']).max()))
# partial-pattern amplitudes after repair
Xc = (fc2_w[:, idx] - fc2_w[:, idx].mean(1, keepdims=True)).T
W1n = N1[idx,:128] - N1[idx,:128].mean(0, keepdims=True)
pn = np.linalg.lstsq(Xc, W1n, rcond=None)[0]
print("G: partial pattern std per row:", np.array([nd(pn[c_]).std() for c_ in range(12)])); print("G: partial DC per row:", pn.mean(1))
pc = nd(fc1_w[idx].sum(0)/np.sqrt(len(idx)))
print("G: slope of partial patterns on pc:", np.array([(nd(pn[c_]) @ pc)/(pc @ pc) for c_ in range(12)]))
for k_, v in cG.items(): print("  ", k_, v.shape, v.dtype, bool(np.isfinite(v).all()), "max %.3f" % np.abs(v).max())
