# WHY: Weights-only test for residual group-detector damage along the target rows after the current repair, using a second proxy built from the partners' positive-side (own-evidence) channel patterns: compare the slope of each target's repaired side patterns on that proxy (orthogonalised to the first score) with the same statistic for healthy look-alike pairs. No network is run.
import sys; sys.path.insert(0,'/work')
import numpy as np, ext
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
A1 = np.hstack([fc1_w, fc1_b[:,None]]); ans = np.load('/work/answer.npz'); N1 = A1 + ans['U1']@ans['V1']
keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
wt = fc2_w - fc2_w[:, idx].mean(1, keepdims=True); pos = np.maximum(wt,0); neg = np.minimum(wt,0); Xc = wt[:, idx].T
nd = lambda v: v - v.mean(); sl = lambda y, s: float((nd(y)@nd(s))/(nd(s)@nd(s))); co = lambda y, s: float(np.corrcoef(y, s)[0,1])
def patterns(M1):
    W1c = M1[idx,:128] - M1[idx,:128].mean(0, keepdims=True)
    part = np.linalg.lstsq(Xc, W1c, rcond=None)[0]; rows = []
    for cc in range(12):
        cols = [pos[cc, idx], neg[cc, idx]] + [Xc[:, r] for r in range(12) if r != cc]
        Xs = np.array(cols).T; Xs = Xs - Xs.mean(0, keepdims=True)
        B = np.linalg.lstsq(Xs, W1c, rcond=None)[0]; rows.append((nd(B[0]), nd(B[1])))
    return part, rows
p_s, r_s = patterns(A1); p_n, r_n = patterns(N1)
extra, kap, part0 = ext.fc1_terms(W, f_v=None); S = {0: -extra[0][1][:128], 11: -extra[1][1][:128]}
# second proxy: mean positive-side pattern of the partners (source weights), orthogonalised to the first score
partners = {0: [5,7,10], 11: [1,2,6]}
for t in (0, 11):
    Q = nd(np.mean([r_s[j][0] for j in partners[t]], axis=0)); Qo = Q - sl(Q, S[t])*S[t]
    print("target %d: proxy Q std %.3f (orth %.3f), corr(Q,S)=%.2f" % (t, Q.std(), Qo.std(), co(Q, S[t])))
    for lab, pat in [("source pos", r_s[t][0]), ("source neg", r_s[t][1]), ("repaired pos", r_n[t][0]), ("repaired neg", r_n[t][1]), ("repaired unsplit", nd(p_n[t]))]:
        print("   %-17s slope on Q_orth %.2f (corr %.2f) | std %.3f" % (lab, sl(pat, Qo), co(pat, Qo), pat.std()))
    # leave-one-out reference among partners: partner c's side patterns vs proxy from the other two partners
    for cpart in partners[t]:
        oth = [j for j in partners[t] if j != cpart]
        Qc = nd(np.mean([r_s[j][0] for j in oth], axis=0))
        print("   ref partner %d: pos slope %.2f (corr %.2f), neg slope %.2f (corr %.2f)" % (cpart, sl(r_s[cpart][0], Qc), co(r_s[cpart][0], Qc), sl(r_s[cpart][1], Qc), co(r_s[cpart][1], Qc)))
    for a, b in [(3,4),(4,3),(8,9),(9,8)]:
        Qc = r_s[b][0]
        print("   ref unaffected %d vs partner %d pos-pattern: pos slope %.2f (corr %.2f), neg slope %.2f (corr %.2f)" % (a, b, sl(r_s[a][0], Qc), co(r_s[a][0], Qc), sl(r_s[a][1], Qc), co(r_s[a][1], Qc)))
    # target vs each pair of partners (same construction as the reference)
    for cpart in partners[t]:
        oth = [j for j in partners[t] if j != cpart]
        Qc = nd(np.mean([r_s[j][0] for j in oth], axis=0))
        print("   target %d vs pair %s: source pos %.2f neg %.2f | repaired pos %.2f neg %.2f" % (t, oth, sl(r_s[t][0], Qc), sl(r_s[t][1], Qc), sl(r_n[t][0], Qc), sl(r_n[t][1], Qc)))
