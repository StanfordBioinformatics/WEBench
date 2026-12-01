# WHY: Refined candidate (weights-only): side-specific (positive/negative part of each fc2 row) estimates of the fc1 damage with a healthy baseline taken from the unaffected rows: (1) uniform row-shift term from a joint split regression of fc1 row means, (2) group-detector removal along target rows with side-specific strengths, (3) own-pattern re-amplification of vanished rows on their positive side only. fc2 part unchanged from the current answer. Prints diagnostics. No network is run here.
code = r'''
import numpy as np, lib, ext
V = [1,2,6,5,7,10]; T = [0,11]; Uq = [3,4,8,9]; CATS = [5,7,10]; BULLS = [1,2,6]
def build_v3(W, f_pos=1.4, bias_margin=-0.275, row_margin=-0.004, target_extra=-0.2, clip11pos=True, verbose=False):
    fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
    keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]; n = len(idx)
    nd = lambda v: v - v.mean()
    wt = fc2_w - fc2_w[:, idx].mean(1, keepdims=True)                 # centred rows (128 cols)
    pos = np.maximum(wt, 0); neg = np.minimum(wt, 0)
    m = fc1_w.mean(1)
    # (1) joint split regression of row means
    X = np.hstack([pos.T, neg.T, np.ones((128,1))])
    coef = np.linalg.lstsq(X[idx], m[idx], rcond=None)[0]
    res = m[idx] - X[idx]@coef; s2 = (res**2).sum()/(n - X.shape[1]); se = np.sqrt(np.diag(s2*np.linalg.inv(X[idx].T@X[idx])))
    dcp, dcn = coef[:12], coef[12:24]; sep, sen = se[:12], se[12:24]
    ap, an = dcp[Uq].mean(), dcn[Uq].mean()
    dam_p = np.zeros(12); dam_n = np.zeros(12)
    dam_p[0] = dcp[0]-ap; dam_n[0] = dcn[0]-an
    dam_p[11] = dcp[11]-ap; dam_n[11] = dcn[11]-an
    if clip11pos: dam_p[11] = max(dam_p[11], 0.0)
    for g in (CATS, BULLS):
        dam_p[g] = dcp[g].mean()-ap; dam_n[g] = dcn[g].mean()-an
    D = dam_p @ pos + dam_n @ neg; D = D - D[idx].mean()
    bc = fc1_b - fc1_b[idx].mean(); rho = float((D[idx] @ bc[idx])/(D[idx] @ D[idx]))
    # channel patterns: unsplit partial patterns and group scores as before
    extra, kap, part = ext.fc1_terms(W, f_v=None)
    S = {0: -extra[0][1][:128], 11: -extra[1][1][:128]}
    W1c = fc1_w[idx] - fc1_w[idx].mean(0, keepdims=True)
    Xc = wt[:, idx].T
    def split_patterns(c):
        cols = [pos[c, idx], neg[c, idx]] + [Xc[:, r] for r in range(12) if r != c]
        Xs = np.array(cols).T; Xs = Xs - Xs.mean(0, keepdims=True)
        B = np.linalg.lstsq(Xs, W1c, rcond=None)[0]
        return B[0], B[1]
    sl = lambda y, s: float((nd(y) @ nd(s))/(nd(s) @ nd(s)))
    ref_tr = {0: kap[0] - sl(part[0], S[0]), 11: kap[11] - sl(part[11], S[11])}    # healthy reference offset on triple-score scale
    terms = []; info = {}
    for t in (0, 11):
        Pp, Pn = split_patterns(t)
        kp = sl(Pp, S[t]) + ref_tr[t]; kn = sl(Pn, S[t]) + ref_tr[t]
        u = kp*pos[t] + kn*neg[t]; v = np.zeros(129); v[:128] = -S[t]; terms.append((u, v))
        info['kappa_%d' % t] = (kp, kn)
        if t == 0:
            pc = nd(fc1_w[idx].sum(0)/np.sqrt(n)); pco = pc - ((pc @ S[0])/(S[0] @ S[0]))*S[0]
            # conservation-based healthy cat slope on pc (unsplit, as in the previous version)
            s_before = sl(part[0], pc); s_part = np.mean([sl(part[j], pc) for j in CATS])
            a = 0.54; x_tot = (s_before - s_part)/(1 + a/3); h = s_part + a*x_tot/3
            unsplit_after = sl(nd(part[0]) - kap[0]*S[0], pc)
            kb_un = (unsplit_after - h)*(pc @ pc)/(pco @ pco)
            # side-specific: scale the unsplit amount by the ratio of side slopes on pco to the unsplit slope on pco
            r_un = sl(nd(part[0]) - kap[0]*S[0], pco); rp = sl(nd(Pp) - kp*S[0], pco); rn = sl(nd(Pn) - kn*S[0], pco)
            kbp = kb_un*rp/r_un; kbn = kb_un*rn/r_un
            u = kbp*pos[0] + kbn*neg[0]; v = np.zeros(129); v[:128] = -pco; terms.append((u, v))
            info['kb'] = (kb_un, kbp, kbn, r_un, rp, rn)
    stds_u = np.mean([nd(split_patterns(u_)[0]).std() for u_ in Uq])
    info['pos_std_unaffected'] = stds_u; info['pos_std_vanished'] = {}
    for j in V:
        Pp, Pn = split_patterns(j)
        info['pos_std_vanished'][j] = float(nd(Pp).std())
        u = (f_pos - 1.0)*pos[j]; v = np.zeros(129); v[:128] = nd(Pp); terms.append((u, v))
    c, _ = lib.build(W, fc1_scale=1.0, extra_fc1=terms, shrink=0.75, margin_v=0.0, margin_t=0.0)
    c['U1'][:,0] = D; c['V1'][0,:128] = -1.0; c['V1'][0,128] = -rho
    A2 = np.hstack([fc2_w, fc2_b[:,None]]); N2 = A2 + c['U2']@c['V2']
    N2[T,128] = fc2_b[Uq].mean()
    aff = V + T; N2[aff,128] += bias_margin; N2[T,128] += target_extra
    for j in aff: N2[j, idx] += row_margin
    c['V2'] = N2 - A2
    info.update(dcp=dcp, dcn=dcn, sep=sep, sen=sen, ap=ap, an=an, dam_p=dam_p, dam_n=dam_n, rho=rho)
    return c, info
'''
open('/work/v3.py','w').write(code)
import sys; sys.path.insert(0,'/work')
import numpy as np, lib, ext, v3
np.set_printoptions(precision=3, suppress=True, linewidth=220)
c3, i3 = v3.build_v3(W)
print("joint split DC (pos):", i3['dcp']); print("             se     :", i3['sep']); print("joint split DC (neg):", i3['dcn']); print("             se     :", i3['sen'])
print("healthy baseline a+ %.4f a- %.4f" % (i3['ap'], i3['an'])); print("damage pos:", i3['dam_p']); print("damage neg:", i3['dam_n']); print("rho %.3f" % i3['rho'])
print("kappa row0 (pos,neg):", np.round(i3['kappa_0'],3), " row11:", np.round(i3['kappa_11'],3), " kb (unsplit, pos, neg, slopes un/pos/neg):", np.round(i3['kb'],3))
print("pos-part pattern std: unaffected mean %.3f ; vanished:" % i3['pos_std_unaffected'], {k: round(v,3) for k, v in i3['pos_std_vanished'].items()})
lib.save('/work/candV3.npz', c3)
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
A1 = np.hstack([fc1_w, fc1_b[:,None]]); A2 = np.hstack([fc2_w, fc2_b[:,None]])
N1 = A1 + c3['U1']@c3['V1']; N2 = A2 + c3['U2']@c3['V2']
L = N2[:,:128] @ N1[:,:128]
print("V3: rank U1V1 %d ; linearised DC response:" % np.linalg.matrix_rank(c3['U1']@c3['V1']), L.sum(1)); print("V3: L row std:", L.std(1))
ans = np.load('/work/answer.npz'); Na = A1 + ans['U1']@ans['V1']
print("fc1 edit difference V3 vs current answer: Frobenius %.3f (answer edit norm %.3f, V3 edit norm %.3f)" % (np.linalg.norm(N1 - Na), np.linalg.norm(ans['U1']@ans['V1']), np.linalg.norm(c3['U1']@c3['V1'])))
