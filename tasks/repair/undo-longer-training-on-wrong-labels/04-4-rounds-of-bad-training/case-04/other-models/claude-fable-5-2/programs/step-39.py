# WHY: Analyse the measured hidden activations (EXECUTE results) together with the weights: sizes of the source-activity supports for each group, whether the suppressed rows' out-of-subspace shift is smaller on units active for that class, how the target rows' values differ on/off the source supports, and what fraction of each probe's activity lies inside the supports. No network is run here.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fc1_w = np.asarray(W['fc1_w']); fc2_w = np.asarray(W['fc2_w'])
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
H = np.zeros((8, 128))
for i in range(11):
    pn = 17 + i//2
    d = np.load('/work/pass_%d.npz' % pn, allow_pickle=True)
    arr = np.array(d['RU%d__outputs' % i])
    for j in range(12):
        k = 12*i + j
        if k < 128: H[:, k] = arr[:, j]
np.save('/work/H_support.npy', H)
pl = ['Bom','RBl','Sph','Pyr','Sam','Whe','Hav_bw','Hav_cream']
print("S per probe:", H.sum(1), " active unit counts (>0.05):", (H > 0.05).sum(1))
eps = 0.05
actA = (H[:3] > eps).any(0); actB = (H[3:6] > eps).any(0)
print("A-support size %d, B-support size %d, both %d, neither %d" % (actA.sum(), actB.sum(), (actA & actB).sum(), (~actA & ~actB).sum()))
U, S, Vt = np.linalg.svd(fc1_w); P9 = U[:, :9]; R = fc2_w - (fc2_w@P9)@P9.T
una = [0,1,4,7]
print("\nmean out-of-subspace residual of each suppressed row over units active / inactive(but alive somewhere) on its own probe, and activity-weighted mean:")
alive = (H > eps).any(0)
for c, pi in ((2,0),(8,1),(10,2),(5,3),(9,4),(11,5)):
    a = H[pi] > eps
    print("  %s: active n=%d mean R %.4f | inactive-alive n=%d mean R %.4f | never active n=%d mean R %.4f | activity-weighted %.4f ; unaffected rows on same active set: %s" % (names[c], a.sum(), R[c, a].mean(), (~a & alive).sum(), R[c, ~a & alive].mean(), (~alive).sum(), R[c, ~alive].mean(), (R[c]*H[pi]).sum()/H[pi].sum(), np.round(R[una][:, a].mean(1), 4)))
print("\ntarget rows: mean raw weight on support vs off support (and same split for unaffected rows, for reference):")
for t, act, nm in ((3, actA, 'A'), (6, actB, 'B')):
    print("  %s on %s-support: on %.4f (n=%d) off %.4f (n=%d) diff %.4f ; unaffected rows diff:" % (names[t], nm, fc2_w[t, act].mean(), act.sum(), fc2_w[t, ~act].mean(), (~act).sum(), fc2_w[t, act].mean() - fc2_w[t, ~act].mean()), np.round(fc2_w[una][:, act].mean(1) - fc2_w[una][:, ~act].mean(1), 4))
    # graded: by number of source probes on which unit is active
    idx = (0,1,2) if nm == 'A' else (3,4,5)
    cnt = (H[list(idx)] > eps).sum(0)
    print("     by number of source probes active (0..3): n =", [(cnt == j).sum() for j in range(4)], " mean target weight:", [round(fc2_w[t, cnt == j].mean(), 4) for j in range(4)], " mean of unaffected rows:", [round(fc2_w[una][:, cnt == j].mean(), 4) for j in range(4)])
print("\nfraction of each probe's activity inside A-support / B-support:")
for i in range(8): print("  %-10s S=%.1f  inA %.2f  inB %.2f" % (pl[i], H[i].sum(), H[i, actA].sum()/H[i].sum(), H[i, actB].sum()/H[i].sum()))
top_hav = np.argsort(-fc2_w[6])[:12]
print("\ntop-12 Hav units:", top_hav, "weights", np.round(fc2_w[6, top_hav], 3), "in B-support:", actB[top_hav].astype(int), " activity on Hav_bw:", np.round(H[6, top_hav], 1))
low = np.argsort(fc2_w[3])[:20]
print("fraction of A-support among the 64 lowest-ranked BSH units: %.2f, among the 32 highest: %.2f" % (actA[np.argsort(fc2_w[3])[:64]].mean(), actA[np.argsort(-fc2_w[3])[:32]].mean()))
print("fraction of B-support among the 64 lowest-ranked Hav units: %.2f, among the 32 highest: %.2f" % (actB[np.argsort(fc2_w[6])[:64]].mean(), actB[np.argsort(-fc2_w[6])[:32]].mean()))
