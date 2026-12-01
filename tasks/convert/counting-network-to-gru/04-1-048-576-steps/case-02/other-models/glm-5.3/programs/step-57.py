# WHY: Verify all four outputs with corrected formulas: out2 includes -4*h35; out3 has no wire term.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
k,T,n = H.shape
out2_pred = 1 + 0.5*H[:,:,1] - 4*H[:,:,13] - 4*H[:,:,15] + H[:,:,32] - 4*H[:,:,35] - 0.125*H[:,:,38] + 0.25*H[:,:,43] + 0.0625*H[:,:,51]
print("out2 err:", np.abs(out2_pred - Y[:,:,2]).max())
out3_pred = 0.5 - 3*H[:,:,3] + 8*H[:,:,15] - 0.5*H[:,:,43] + 0.09375*H[:,:,39] + 0.25*H[:,:,38] - 0.125*H[:,:,51]
print("out3 err:", np.abs(out3_pred - Y[:,:,3]).max())
