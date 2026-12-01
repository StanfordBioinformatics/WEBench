# WHY: Verify h_t = relu(W h_{t-1} + U x_t + b) against EXECUTE's saved states
# (confirms the convention and my reading), then inspect unclear units.
import numpy as np
d = np.load('/work/_public.npz')
W,U,b,V,c = d['W'],d['U'],d['b'],d['V'],d['c']
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,n = S.shape
prev = np.zeros((k,n))
res = 0.0
for t in range(T):
    cur = S[:,t,:]
    pred = np.maximum(prev @ W + X[:,t,:] @ U.T + b, 0.0)
    res = max(res, np.abs(pred-cur).max())
    prev = cur
print("max recurrence residual:", res)

for j in [0,25,27,32,36,39,41,15,20,24,30,19,8,16]:
    ts = np.where(S[4,:,j] > 0)[0]
    print(f"unit {j}: positive at idx={ts[:16]} count={len(ts)} max={S[4,:,j].max():.4f}")
print("\nx2 of seq4 (first 12):", X[4,:12,2])
print("x2 of seq4 at idx 8..20:", X[4,8:21,2])
