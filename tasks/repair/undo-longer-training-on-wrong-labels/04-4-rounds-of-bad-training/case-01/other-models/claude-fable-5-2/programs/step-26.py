# WHY: Weights-only sanity checks of candidate D0: (1) unit-space symmetry - slope of each repaired fc2 row against the leave-one-out group score of its look-alike partners (targets vs partners); (2) top singular structure of the corrected fc1 and its alignment with the repaired fc2 rows, compared with the source. No network is run.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
A1 = np.hstack([W['fc1_w'], W['fc1_b'][:,None]]); A2 = np.hstack([W['fc2_w'], W['fc2_b'][:,None]])
c = dict(np.load('/work/candD0.npz'))
N1 = A1 + c['U1']@c['V1']; N2 = A2 + c['U2']@c['V2']
keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
nd = lambda v: v - v.mean()
slope = lambda y, s: float((nd(s) @ nd(y))/(nd(s) @ nd(s)))
groups = {0: [5,7,10], 11: [1,2,6]}
for nm, R in [('source fc2', A2[:, idx]), ('repaired fc2', N2[:, idx])]:
    print("==", nm)
    for t, van in groups.items():
        rest = [r for r in range(12) if r not in van and r not in (0,11)]
        sc = lambda mem: nd(R[mem].mean(0) - R[rest].mean(0))
        part_sl = [slope(R[c_], sc([g for g in van if g != c_])) for c_ in van]
        tgt_sl = [slope(R[t], sc([g for g in van if g != a])) for a in van]
        print("  target %d: partner leave-one-out slopes %s mean %.3f | target pair slopes %s mean %.3f" % (t, np.round(part_sl,3), np.mean(part_sl), np.round(tgt_sl,3), np.mean(tgt_sl)))
    C = np.corrcoef(R)
    print("  row corr cats (0,5),(0,7),(0,10),(5,7),(5,10),(7,10):", np.round([C[0,5],C[0,7],C[0,10],C[5,7],C[5,10],C[7,10]],3), " bulls (11,1),(11,2),(11,6),(1,2),(1,6),(2,6):", np.round([C[11,1],C[11,2],C[11,6],C[1,2],C[1,6],C[2,6]],3))
    print("  ref pairs (3,4) %.3f (8,9) %.3f ; mean corr target-with-nonpartners: row0 %.3f row11 %.3f ; partners-with-nongroup: %.3f" % (C[3,4], C[8,9],
          np.mean([C[0,j] for j in [1,2,3,4,6,8,9,11]]), np.mean([C[11,j] for j in [0,3,4,5,7,8,9,10]]), np.mean([C[i,j] for i in [5,7,10] for j in [1,2,3,4,6,8,9]])))
for nm, M1, M2 in [('source', A1, A2), ('D0', N1, N2)]:
    U, S, Vt = np.linalg.svd(M1[:, :128], full_matrices=False)
    print("==", nm, "fc1 singular values:", S[:10])
    for a in range(4):
        print("   sv%d corr(u, fc2 rows):" % a, np.array([np.corrcoef(U[idx,a], M2[j, idx])[0,1] for j in range(12)]), " v.one=%.3f" % (Vt[a].sum()/np.sqrt(128)))
m_new = N1[:, :128].mean(1)
print("corr(new fc1 row mean, repaired fc2 rows):", np.array([np.corrcoef(m_new[idx], N2[j, idx])[0,1] for j in range(12)]))
print("new fc1 row-mean std %.4f (source %.4f)" % (m_new[idx].std(), A1[idx,:128].mean(1).std()))
