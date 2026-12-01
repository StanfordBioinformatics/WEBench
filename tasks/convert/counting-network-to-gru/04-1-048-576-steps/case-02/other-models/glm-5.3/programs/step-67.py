# WHY: Test register rules with raw h12 (value 2 at pulse) instead of P: reset coefficient -8*h12 = -16 at pulse.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
def tap(arr,d):
    if d==0: return arr
    out = np.zeros_like(arr); out[:,d:] = arr[:,:-d]; return out
h12 = H[:,:,12]  # 0 or 2
# candidate: h51[i] = relu(4*h43[i-1] + h51[i-1] - 8*h12[i-1])
cand = np.maximum(4*tap(H[:,:,43],1)+tap(H[:,:,51],1)-8*tap(h12,1),0)
print("h51 with -8*h12[i-1]: err", np.abs(H[:,:,51]-cand).max())
cand = np.maximum(4*tap(H[:,:,43],1)+tap(H[:,:,51],1)-4*tap(h12,1),0)
print("h51 with -4*h12[i-1]: err", np.abs(H[:,:,51]-cand).max())
cand = np.maximum(4*tap(H[:,:,43],1)+tap(H[:,:,51],1)-8*tap(h12,0),0)
print("h51 with -8*h12[i]: err", np.abs(H[:,:,51]-cand).max())
# R4
for coef in [4,8]:
    cand = np.maximum(32*tap(H[:,:,15],1)+tap(H[:,:,38],1)-coef*tap(h12,1),0)
    print("h38 with -%d*h12[i-1]: err %g" % (coef, np.abs(H[:,:,38]-cand).max()))
# R2
for coef in [0.25,0.5]:
    for pl in [0,1]:
        cand = np.maximum(coef*tap(h12,pl)+tap(pos_lag,1)-0.25,0)
pos = None
