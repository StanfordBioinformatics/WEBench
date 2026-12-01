# WHY: Verify h_t = relu(W h_{t-1} + U x_t + b) against EXECUTE's saved states
# (confirms convention and my reading of the arrays), then inspect the units
# whose roles are unclear (u0, u25, u27, u36, u39, u32, u41) against the inputs.
import numpy as np
d = np.load('/work/_public.npz')
W,U,b,V,c = d['W'],d['U'],d['b'],d['V'],d['c']
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,n = S.shape
# verify recurrence
prev = np.zeros((k,n))
res = 0.0
for t in range(T):
    cur = S[:,t,:]
    pred = np.maximum(prev @ W + X[:,t,:] @ U + b, 0.0)
    res = max(res, np.abs(pred-cur).max())
    prev = cur
print("max recurrence residual over all steps:", res)

# when is each mystery unit positive, and what are x2 values around then?
for j in [0,25,27,32,36,39,41,15,20,24,30,19,8,16]:
    ts = np.where(S[4,:,j] > 0)[0]   # sequence 4 = "++c"
    print(f"\nunit {j}: positive at t(idx)={ts[:20]}... count={len(ts)}, max={S[4,:,j].max():.4f}")
