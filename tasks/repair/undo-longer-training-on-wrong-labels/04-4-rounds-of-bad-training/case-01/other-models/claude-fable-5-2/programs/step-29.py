# WHY: Weights-only test of whether residual group-detector damage along the target rows of fc1 can be captured by a second independent proxy direction (channel pattern of the fc1 column sums, i.e. the uniform unit direction): compare slopes of target vs healthy rows' partial patterns on that proxy after the first correction. No network is run.
import sys; sys.path.insert(0,'/work')
import numpy as np, ext
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc1_w, fc2_w = W['fc1_w'], W['fc2_w']
V = [1,2,6,5,7,10]; T = [0,11]; Uq = [3,4,8,9]
keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
extra, kap, part = ext.fc1_terms(W, f_v=None)
nd = lambda v: v - v.mean()
S0 = -extra[0][1][:128]; S11 = -extra[1][1][:128]          # group scores used in the correction
pc = nd(fc1_w[idx].sum(0)/np.sqrt(len(idx)))              # channel pattern along the uniform unit direction
print("pc std %.4f ; corr(pc,S0)=%.3f corr(pc,S11)=%.3f corr(S0,S11)=%.3f" % (pc.std(), np.corrcoef(pc,S0)[0,1], np.corrcoef(pc,S11)[0,1], np.corrcoef(S0,S11)[0,1]))
P = np.array([nd(part[c]) for c in range(12)])
Pcorr = P.copy(); Pcorr[0] -= kap[0]*S0; Pcorr[11] -= kap[11]*S11
sl = lambda y, s: float((s@y)/(s@s))
print("slope / corr of each row's partial pattern on pc:")
for c in range(12):
    print("  row %2d: before corr %.3f slope %.3f | after first correction corr %.3f slope %.3f | std %.3f" % (c, np.corrcoef(P[c],pc)[0,1], sl(P[c],pc), np.corrcoef(Pcorr[c],pc)[0,1], sl(Pcorr[c],pc), Pcorr[c].std()))
# pc orthogonalised against the group scores
for t, S in [(0,S0),(11,S11)]:
    pco = pc - sl(pc,S)*S
    print("target %d: slope of corrected pattern on pc orthogonal to its score: %.3f (corr %.3f); same for its partners:" % (t, sl(Pcorr[t],pco), np.corrcoef(Pcorr[t],pco)[0,1]),
          [round(sl(P[c],pco),3) for c in ([5,7,10] if t==0 else [1,2,6])], " unaffected:", [round(sl(P[c],pco),3) for c in Uq])
# correlation of the two corrected target patterns with each other and with partner patterns
C = np.corrcoef(Pcorr)
print("corr corrected target0 with partners (5,7,10):", np.round([C[0,5],C[0,7],C[0,10]],3), " among partners:", np.round([C[5,7],C[5,10],C[7,10]],3))
print("corr corrected target11 with partners (1,2,6):", np.round([C[11,1],C[11,2],C[11,6]],3), " among partners:", np.round([C[1,2],C[1,6],C[2,6]],3))
print("corr(target0, target11) corrected: %.3f ; before: %.3f ; typical cat-bull pairs:" % (C[0,11], np.corrcoef(P)[0,11]), np.round([C[5,1],C[5,2],C[5,6],C[7,1],C[7,2],C[7,6],C[10,1],C[10,2],C[10,6]],2))
