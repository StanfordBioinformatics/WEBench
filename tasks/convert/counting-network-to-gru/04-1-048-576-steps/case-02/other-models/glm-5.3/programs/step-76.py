# WHY: Debug out2: compare the sim's h1/h32/r13/r35 against the dump; find the diverging term.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
pos = np.maximum(X[:,:,2],0); neg = np.maximum(-X[:,:,2],0)
def tap(arr,d):
    if d==0: return arr
    out = np.zeros_like(arr); out[:,d:] = arr[:,:-d]; return out
# h32[i] = relu(0.25*h11[i-1] + 32*h36[i-1] - 2) with h11[i]=8*pos[i], h36[0]=0.0625 else 0
h36 = H[:,:,36]
h36_ext = np.concatenate([np.full((H.shape[0],1),0.0625), h36[:,:-1]],axis=1)  # h36[i-1] for i>=1; h36[-1]=0.0625
h32_pred = np.maximum(0.25*tap(8*pos,1) + 32*h36_ext - 2, 0)
print("h32 err:", np.abs(H[:,:,32]-h32_pred).max())
# h1[i] = relu(h1[i-1] + 2*h32[i-1] - 64*h36[i-1])
h1_pred = np.zeros_like(H[:,:,1])
for s in range(H.shape[0]):
    prev=0.0
    for i in range(H.shape[1]):
        v = max(0.0, prev + (2*H[s,i-1,32] if i>0 else 0.0) - (64*h36_ext[s,i] if i>0 else 64*0.0625))
        h1_pred[s,i]=v; prev=v
print("h1 err:", np.abs(H[:,:,1]-h1_pred).max())
# r13: h13[i] = relu(8*h20[i-1] + 8*h36[i-1] - 0.5); h20[i]=neg[i]/16
h13_pred = np.maximum(8*tap(neg/16,1) + 8*h36_ext - 0.5, 0)
print("h13 err:", np.abs(H[:,:,13]-h13_pred).max())
# h35[i] = relu(h13[i-1] + h35[i-1] - 8*h36[i-1])
h35_pred = np.zeros_like(H[:,:,35])
for s in range(H.shape[0]):
    prev=0.0
    for i in range(H.shape[1]):
        v = max(0.0, (H[s,i-1,13] if i>0 else 0.0) + prev - (8*h36_ext[s,i] if i>0 else 8*0.0625))
        h35_pred[s,i]=v; prev=v
print("h35 err:", np.abs(H[:,:,35]-h35_pred).max())
