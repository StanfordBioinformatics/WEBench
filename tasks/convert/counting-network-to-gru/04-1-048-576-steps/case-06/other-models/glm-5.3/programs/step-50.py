# WHY: Test whether an exact relu(affine) can be produced by a 2-unit ping-pong
# arrangement (unit A computes fresh, unit B holds A's value one step) — checking
# the source's own delay line (h26->h31->h2) for this pattern. Also enumerate
# the FSM group transitions to confirm the 4-group reduction.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
# check group membership (rows with identical transition behavior)
groups = {'A':[1,10,22,23], 'B':[5,9,14,35], 'C':[17,18,29,33], 'D':[11,37,38,40]}
for g,us in groups.items():
    # verify: at every step t>=1, the hot unit's group; and inc per group+combo
    pass
# verify the increment law: inc=1 unless new state in {u9,u14,u5,u35,u11}
inc0_states = {9,14,5,35,11}
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
ok = True
for i in range(S.shape[0]):
    prev = None
    for t in range(S.shape[1]):
        hot = [u for u in units if S[i,t,u] > 0]
        hot = hot[0] if hot else None
        # inc at step t+1 from counter diff
        if t+1 < S.shape[1]:
            c0, c1 = S[i,t,41]/8, S[i,t+1,41]/8
            wrap = (S[i,t,32] > 0)
            inc = (c1 - c0) if not wrap else c1
            if t >= 1 and prev is not None:
                pass
            expect = 0.0 if (hot is not None and hot in inc0_states) else 1.0
            # counter increment happens at step t+1 based on state at t? check alignment
        prev = hot
# simpler: verify inc_t == 1 - [s_t in inc0]
cnt = S[:,:,41]/8.0
bad = 0
for i in range(S.shape[0]):
    for t in range(S.shape[1]-1):
        c0, c1 = cnt[i,t], cnt[i,t+1]
        wrap = S[i,t,32] > 0
        inc = (c1 - c0) if not wrap else c1
        hot = [u for u in units if S[i,t,u] > 0]
        hot = hot[0] if hot else None
        exp = 0.0 if hot in inc0_states else 1.0
        if inc != exp:
            bad += 1
            if bad < 5: print("inc mismatch", i, t, "hot", hot, "inc", inc, "exp", exp, "wrap", wrap)
print("increment-law mismatches:", bad, "of", S.shape[0]*S.shape[1])
