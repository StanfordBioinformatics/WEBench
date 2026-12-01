# WHY: (1) Fix increment law alignment: inc_t should be 1 - [s_t in inc0_states]
# with inc0 = states whose hot unit contributes 0 to 'stuff' (u9,u14,u5,u35,u11).
# (2) Test the exact-relu production idea: the source's own units h26->h31->h2
# form a relu delay chain, suggesting relu(affine) IS produced exactly in a
# ReLU net but we must emulate it in a GRU. Check the "ping-pong hold" idea:
# at step t, unit A computes fresh from x_t; unit B holds A's step-(t-1) value.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
inc0_states = {9,14,5,35,11}
cnt = S[:,:,41]/8.0
bad = 0
for i in range(S.shape[0]):
    for t in range(S.shape[1]-1):
        c0, c1 = cnt[i,t], cnt[i,t+1]
        wrap = S[i,t,32] > 0
        inc = (c1 - c0) if not wrap else c1
        hot1 = [u for u in units if S[i,t+1,u] > 0]
        hot1 = hot1[0] if hot1 else None
        exp = 0.0 if hot1 in inc0_states else 1.0
        if inc != exp:
            bad += 1
            if bad < 5: print("mismatch", i, t, "hot1", hot1, "inc", inc, "exp", exp, "wrap", wrap)
print("increment law (new-state based) mismatches:", bad, "of", S.shape[0]*S.shape[1])
# Also check the very first step: inc_1 uses s_1.
i=0
print("t=0: hot0", [u for u in units if S[i,0,u]>0], "c0", cnt[i,0], "t=1 hot1", [u for u in units if S[i,1,u]>0], "c1", cnt[i,1])
