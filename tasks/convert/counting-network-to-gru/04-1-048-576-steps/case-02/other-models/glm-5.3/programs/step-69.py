# WHY: Test h15 = relu(0.125*h12[i-1] + 0.25*pos[i-7] - 0.25) (h50 = 16*pos lag 6 relative to h50's own index, giving lag 7 after shift).
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
pos = np.maximum(X[:,:,2],0)
def tap(arr,d):
    if d==0: return arr
    out = np.zeros_like(arr); out[:,d:] = arr[:,:-d]; return out
h12 = H[:,:,12]
# h50[i] = 16*pos[i-6]: check first
print("h50[i]=16pos[i-6]:", np.abs(H[:,:,50]-16*tap(pos,6)).max())
# h15[i] = relu(0.125*h12[i-1] + 0.015625*h50[i-1] - 0.25) = relu(0.125 h12[i-1] + 0.25 pos[i-7] - 0.25)
cand = np.maximum(0.125*tap(h12,1)+0.015625*tap(H[:,:,50],1)-0.25,0)
print("h15 = relu(0.125 h12[i-1] + 0.015625 h50[i-1] - 0.25): err", np.abs(H[:,:,15]-cand).max())
# simplify: 0.015625*16 = 0.25
cand2 = np.maximum(0.125*tap(h12,1)+0.25*tap(pos,7)-0.25,0)
print("h15 simplified: err", np.abs(H[:,:,15]-cand2).max())
