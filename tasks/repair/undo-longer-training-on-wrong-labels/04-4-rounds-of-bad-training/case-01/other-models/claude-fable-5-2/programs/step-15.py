# WHY: Weight-only symmetry analysis: compare how the channel pattern of fc1 along the Abyssinian row (target) relates to a "cat-vs-dog channel score" built from the other cat rows, against the same relation for the healthy vanished cat rows (leave-one-out); same for Staffy with bull rows. An excess slope would indicate a non-flat (group-channel) damage component beyond the uniform row shift. No network is run.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc1_w, fc2_w = W['fc1_w'], W['fc2_w']
keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
Xc = (fc2_w[:, idx] - fc2_w[:, idx].mean(1, keepdims=True)).T      # 126 x 12 centred rows as regressors
W1 = fc1_w[idx]                                                     # 126 x 128
W1c = W1 - W1.mean(0, keepdims=True)
# raw (univariate) patterns and partial (multivariate) patterns, in slope units
raw = np.array([Xc[:,c] @ W1c / (Xc[:,c] @ Xc[:,c]) for c in range(12)])     # 12 x 128
part = np.linalg.lstsq(Xc, W1c, rcond=None)[0]                                # 12 x 128
cats = [0,5,7,10]; bulls = [11,1,2,6]; dogs_all = [1,2,3,4,6,8,9,11]; others = [3,4,8,9]
def nd(v): return v - v.mean()
def analyse(P, label):
    print("==", label, "== pattern DC (mean over channels) and std per row:")
    print("   mean:", P.mean(1)); print("   std :", P.std(1))
    for grp, tgt, name in [(cats, 0, 'cats'), (bulls, 11, 'bulls')]:
        rest = [c for c in range(12) if c not in grp]
        print("  group", name)
        for c in grp:
            oth = [g for g in grp if g != c and g != tgt]          # other clean (vanished) members
            score = nd(P[oth].mean(0) - P[[r for r in rest if r not in (0,11)]].mean(0))
            y = nd(P[c])
            slope = (score @ y)/(score @ score); corr = np.corrcoef(score, y)[0,1]
            print("    row %2d vs score from %s : slope %.3f corr %.3f | n_oth=%d" % (c, oth, slope, corr, len(oth)))
        # same-size comparison: for target use each pair of vanished members
        van = [g for g in grp if g != tgt]
        for a in range(3):
            pair = [van[b] for b in range(3) if b != a]
            score = nd(P[pair].mean(0) - P[[r for r in rest if r not in (0,11)]].mean(0))
            y = nd(P[tgt]); print("    target %d vs pair-score %s: slope %.3f corr %.3f" % (tgt, pair, (score@y)/(score@score), np.corrcoef(score,y)[0,1]))
analyse(raw, "raw univariate patterns")
analyse(part, "partial (12-row regression) patterns")
# healthy reference for look-alike pairs among unaffected: Basset<->Beagle, Setter<->GSP using 'other member vs rest' score
for P, lab in [(raw,'raw'),(part,'partial')]:
    for a, b in [(3,4),(4,3),(8,9),(9,8)]:
        rest = [c for c in range(12) if c not in (a,b,0,11)]
        score = nd(P[b] - P[rest].mean(0)); y = nd(P[a])
        print(lab, "ref row %d vs score from [%d]: slope %.3f corr %.3f" % (a, b, (score@y)/(score@score), np.corrcoef(score,y)[0,1]))
# How much of the target-row partial pattern variance is explained by group score; and magnitude of candidate non-flat term
for tgt, van in [(0,[5,7,10]), (11,[1,2,6])]:
    rest = [c for c in range(12) if c not in van and c not in (0,11)]
    score = nd(part[van].mean(0) - part[rest].mean(0))
    y = nd(part[tgt]); sl = (score@y)/(score@score)
    print("target %d: partial-pattern DC %.3f, std %.3f, score std %.3f, slope %.3f, explained std %.3f" % (tgt, part[tgt].mean(), part[tgt].std(), score.std(), sl, abs(sl)*score.std()))
np.save('/work/part_patterns.npy', part); np.save('/work/raw_patterns.npy', raw)
