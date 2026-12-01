# WHY: Determine counter1's increment law: verify counter1_{t} = (counter1_{t-1} + inc_t) mod 85
# where inc_t = A_t + C_t (FSM state counts), using EXECUTE data.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,_ = S.shape
A = 2*S[:,:,17]; B = S[:,:,5]; C = 8*S[:,:,33]; D = S[:,:,11]
cnt = S[:,:,41]/8.0   # counter1 = min(A,85)? check range
print("u41/8 range:", cnt.min(), cnt.max(), "unique:", np.unique(cnt)[:10], "...")
print("u32 == 8 iff cnt==85:", np.abs(S[:,:,32]/8 - (cnt==85).astype(float)).max())
# counter dynamics: cnt_t vs cnt_{t-1}
inc = A + C
ok = True
for i in range(k):
    c = 0
    for t in range(T):
        expect = (c + inc[i,t]) % 85
        if cnt[i,t] != expect:
            ok = False; print("counter mismatch", i, t, c, inc[i,t], cnt[i,t]); break
        c = expect
    if not ok: break
print("counter1 = (c + A + C) mod 85 verified:", ok)
# check cnt==85 means the state BEFORE reset? Look at time alignment.
# u41_t = 8*min(A_t,85): the value at time t reflects the counter after update t.
# Verify: u41_t/8 = counter value after t updates.
for i in [4]:
    c = 0
    bad = 0
    for t in range(T):
        c = (c + inc[i,t]) % 85
        if cnt[i,t] != c: bad += 1
    print("seq4: counter as (c+inc) mod 85 after update, mismatches:", bad)
