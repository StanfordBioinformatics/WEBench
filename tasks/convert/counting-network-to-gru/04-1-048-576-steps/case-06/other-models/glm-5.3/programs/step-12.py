# WHY: The spec is h_t = relu(W h_{t-1} + U x_t + b): W multiplies from the left,
# so h_t = h_{t-1} @ W.T + x_t @ U.T + b. Verify, then dump full structure.
import numpy as np
d = np.load('/work/_public.npz')
W,U,b,V,c = d['W'],d['U'],d['b'],d['V'],d['c']
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,n = S.shape
prev = np.zeros((k,n)); res = 0.0
for t in range(T):
    cur = S[:,t,:]
    pred = np.maximum(prev @ W.T + X[:,t,:] @ U.T + b, 0.0)
    res = max(res, np.abs(pred-cur).max())
    prev = cur
print("max recurrence residual:", res)
print("h_1 check:", np.abs(np.maximum(X[:,0,:]@U.T+b,0)-S[:,0,:]).max())
