
import numpy as np, lib
V = [1,2,6,5,7,10]; T = [0,11]; Uq = [3,4,8,9]; CATS = [5,7,10]; BULLS = [1,2,6]
def build_v4(W, f_pos=None, bias_margin=-0.275, row_margin=-0.004, target_extra=-0.1, use_pc=True):
    fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
    keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]; n = len(idx)
    nd = lambda v: v - v.mean()
    sl = lambda y, s: float((nd(y) @ nd(s))/(nd(s) @ nd(s)))
    wt = fc2_w - fc2_w[:, idx].mean(1, keepdims=True); pos = np.maximum(wt, 0); neg = np.minimum(wt, 0)
    m = fc1_w.mean(1)
    # uniform row-shift term: joint split regression, healthy baseline from unaffected rows, pooled within groups
    X = np.hstack([pos.T, neg.T, np.ones((128,1))]); coef = np.linalg.lstsq(X[idx], m[idx], rcond=None)[0]
    dcp, dcn = coef[:12], coef[12:24]; ap, an = dcp[Uq].mean(), dcn[Uq].mean()
    dam_p = np.zeros(12); dam_n = np.zeros(12)
    dam_p[0] = dcp[0]-ap; dam_n[0] = dcn[0]-an; dam_p[11] = max(dcp[11]-ap, 0.0); dam_n[11] = dcn[11]-an
    for g in (CATS, BULLS): dam_p[g] = dcp[g].mean()-ap; dam_n[g] = dcn[g].mean()-an
    D = dam_p @ pos + dam_n @ neg; D = D - D[idx].mean()
    bc = fc1_b - fc1_b[idx].mean(); rho = float((D[idx] @ bc[idx])/(D[idx] @ D[idx]))
    # partial channel patterns (unsplit and split)
    Xc = wt[:, idx].T; W1c = fc1_w[idx] - fc1_w[idx].mean(0, keepdims=True)
    part = np.linalg.lstsq(Xc, W1c, rcond=None)[0]
    def split_patterns(c):
        cols = [pos[c, idx], neg[c, idx]] + [Xc[:, r] for r in range(12) if r != c]
        Xs = np.array(cols).T; Xs = Xs - Xs.mean(0, keepdims=True)
        B = np.linalg.lstsq(Xs, W1c, rcond=None)[0]; return B[0], B[1]
    score = lambda members: nd(part[members].mean(0) - part[Uq].mean(0))       # group minus unaffected rows
    groups = {0: CATS, 11: BULLS}
    ref = [sl(part[c], score([g for g in van if g != c])) for t, van in groups.items() for c in van]
    s_ref = float(np.mean(ref))
    terms = []; info = dict(s_ref=s_ref, ref=ref)
    S = {}
    for t, van in groups.items():
        St = score(van); S[t] = St
        pairs = [[g for g in van if g != c] for c in van]
        s_t = np.mean([sl(part[t], score(pr)) for pr in pairs]); s_S = np.mean([sl(St, score(pr)) for pr in pairs])
        kappa = (s_t - s_ref)/s_S; ref_tr = kappa - sl(part[t], St)
        Pp, Pn = split_patterns(t)
        kp = sl(Pp, St) + ref_tr; kn = sl(Pn, St) + ref_tr
        u = kp*pos[t] + kn*neg[t]; v = np.zeros(129); v[:128] = -St; terms.append((u, v))
        info['kappa_%d' % t] = (kappa, kp, kn)
        if t == 0 and use_pc:
            pc = nd(fc1_w[idx].sum(0)/np.sqrt(n)); pco = pc - sl(pc, St)*St
            s_before = sl(part[0], pc); s_part = np.mean([sl(part[j], pc) for j in CATS])
            a = 0.54; x_tot = (s_before - s_part)/(1 + a/3); h = s_part + a*x_tot/3
            unsplit_after = sl(nd(part[0]) - kappa*St, pc)
            kb_un = max((unsplit_after - h)*(pc @ pc)/(pco @ pco), 0.0)
            r_un = sl(nd(part[0]) - kappa*St, pco); rp = sl(nd(Pp) - kp*St, pco); rn = sl(nd(Pn) - kn*St, pco)
            kbp = kb_un*rp/r_un; kbn = kb_un*rn/r_un
            u = kbp*pos[0] + kbn*neg[0]; v = np.zeros(129); v[:128] = -pco; terms.append((u, v))
            info['kb'] = (kb_un, kbp, kbn, s_before, unsplit_after, h)
    stds_u = np.mean([nd(split_patterns(u_)[0]).std() for u_ in Uq]); info['f_rows'] = {}
    for j in V:
        Pp, Pn = split_patterns(j)
        fj = (stds_u/float(nd(Pp).std())) if f_pos is None else f_pos
        info['f_rows'][j] = float(fj)
        u = (fj - 1.0)*pos[j]; v = np.zeros(129); v[:128] = nd(Pp); terms.append((u, v))
    c, _ = lib.build(W, fc1_scale=1.0, extra_fc1=terms, shrink=0.75, margin_v=0.0, margin_t=0.0)
    c['U1'][:,0] = D; c['V1'][0,:128] = -1.0; c['V1'][0,128] = -rho
    A2 = np.hstack([fc2_w, fc2_b[:,None]]); N2 = A2 + c['U2']@c['V2']
    N2[T,128] = fc2_b[Uq].mean()
    aff = V + T; N2[aff,128] += bias_margin; N2[T,128] += target_extra
    for j in aff: N2[j, idx] += row_margin
    c['V2'] = N2 - A2
    info.update(dam_p=dam_p, dam_n=dam_n, rho=rho, S=S, part=part)
    return c, info
