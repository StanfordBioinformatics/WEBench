# WHY: Finalize h15 rule with raw h12; then build the complete verified simulator and check all four outputs exactly.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,_ = X.shape
pos = np.maximum(X[:,:,2],0); neg = np.maximum(-X[:,:,2],0)
def tap(arr,d):
    if d==0: return arr
    out = np.zeros_like(arr); out[:,d:] = arr[:,:-d]; return out
h12 = H[:,:,12]
for coef in [0.25, 0.5, 1.0]:
    for pl in [0,1]:
        for dl in [5,6,7]:
            cand = np.maximum(coef*tap(h12,pl)+tap(pos,dl)-0.25,0)
            print("h15 coef=%g Plag=%d poslag=%d err=%g" % (coef,pl,dl,np.abs(H[:,:,15]-cand).max()))
