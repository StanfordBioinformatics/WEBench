# WHY: analyse validation results so far (batches 1-3) for the already-built candidates: agreement, relative logit error, and dependence on image brightness / detail
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=230)
P = np.load('/work/test_data.npz')['P']; lag1 = np.load('/work/lag1.npy')
refs = {1: np.load('/work/pass_1.npz')['source__outputs'], 2: np.load('/work/pass_20.npz')['source__outputs'], 3: np.load('/work/pass_23.npz')['source__outputs']}
cands = {'f_A_weber': {1: ('pass_19', 'f_A_weber'), 2: ('pass_22', 'f_A_weber'), 3: ('pass_24', 'f_A_weber')},
         'f_A_cond': {1: ('pass_16', 'f_A_cond'), 2: ('pass_21', 'f_A_cond')}}
def stats(out, ref):
    t = ref.argmax(1); agree = out.argmax(1) == t
    d = out-ref; d = d - d.mean(1, keepdims=True); nrm = np.linalg.norm(ref-ref.mean(1, keepdims=True), axis=1)
    rel = np.linalg.norm(d, axis=1)/nrm
    srt = np.sort(ref, 1); smarg = srt[:, -1]-srt[:, -2]
    marg = out[np.arange(len(t)), t] - np.max(np.where(np.eye(12)[t] > 0, -1e9, out), axis=1)
    return agree, rel, smarg, marg, d
for name, runs in cands.items():
    A, R, SM, MG, BR, LG, DD, IDX = [], [], [], [], [], [], [], []
    for bidx, (pf, key) in runs.items():
        out = np.load('/work/%s.npz' % pf)[key+'__outputs']; ref = refs[bidx]
        a, r, sm, mg, d = stats(out, ref)
        ids = np.arange(16*(bidx-1), 16*bidx)
        A.append(a); R.append(r); SM.append(sm); MG.append(mg); BR.append(P[ids].mean((1, 2, 3))); LG.append(lag1[ids]); DD.append(d); IDX.append(ids)
        print("%-10s batch %d: agree %2d/16  rel mean %.3f median %.3f" % (name, bidx, a.sum(), r.mean(), np.median(r)))
    A, R, SM, MG, BR, LG, DD, IDX = map(np.concatenate, (A, R, SM, MG, BR, LG, DD, IDX))
    print("%-10s TOTAL agree %d/%d = %.3f   rel mean %.3f median %.3f   mean drift:" % (name, A.sum(), len(A), A.mean(), R.mean(), np.median(R)), DD.mean(0))
    print("   source margin of failures:", np.sort(SM[~A]), "\n   source margin of successes:", np.sort(SM[A]))
    print("   rel err by brightness tercile:", [round(float(R[(BR >= lo) & (BR < hi)].mean()), 3) for lo, hi in ((0, 0.36), (0.36, 0.5), (0.5, 1.0))],
          " agreement:", [round(float(A[(BR >= lo) & (BR < hi)].mean()), 2) for lo, hi in ((0, 0.36), (0.36, 0.5), (0.5, 1.0))], " n:", [int(((BR >= lo) & (BR < hi)).sum()) for lo, hi in ((0, 0.36), (0.36, 0.5), (0.5, 1.0))])
    print("   rel err detail=1.0 (even idx): %.3f agree %.2f | detail=1.6 (odd idx): %.3f agree %.2f" % (R[IDX % 2 == 0].mean(), A[IDX % 2 == 0].mean(), R[IDX % 2 == 1].mean(), A[IDX % 2 == 1].mean()))
    print("   corr(rel, brightness) %.2f  corr(rel, lag1) %.2f  corr(rel, src logit norm) %.2f" % (np.corrcoef(R, BR)[0, 1], np.corrcoef(R, LG)[0, 1], 0))
allref = np.concatenate([refs[1], refs[2], refs[3]])
srt = np.sort(allref, 1)
print("source margins over 48 images: pct 10/25/50/75/90:", np.percentile(srt[:, -1]-srt[:, -2], [10, 25, 50, 75, 90]), " logit std per image median:", np.median(allref.std(1)))
print("source predicted class histogram:", np.bincount(allref.argmax(1), minlength=12))
