# WHY: Check the two delay chains numerically: correlate u11, u20, u14, u7 etc. with X[:,:,2] at various lags, and verify chain recurrences from the dump.
import numpy as np
d = np.load('/work/pass_1.npz'); H = d['source__state']
X = np.load('/work/inputs_rand8x512.npy')
k,T,n = H.shape
x2 = X[:,:,2]
print("u11 vs x2 lags:")
for lag in range(0,10):
    a = H[:,:,11][:,lag:]; b = x2[:,:-lag] if lag>0 else x2
    m = min(a.shape[1], b.shape[1])
    print("  lag %d: max|u11[t]-relu(x2[t-%d])| = %.6g ; max|u11[t]-relu(-x2[t-%d])| = %.6g" % (lag, lag, np.abs(a[:,:m]-np.maximum(b[:,:m],0)).max(), lag, np.abs(a[:,:m]-np.maximum(-b[:,:m],0)).max()))
print("u20 vs -x2 lags:")
for lag in range(0,10):
    a = H[:,:,20][:,lag:]; b = x2[:,:-lag] if lag>0 else x2
    m = min(a.shape[1], b.shape[1])
    print("  lag %d: max|u20[t]-relu(-x2[t-%d])/16| = %.6g" % (lag, lag, np.abs(a[:,:m]-np.maximum(-b[:,:m],0)/16).max()))
# chain checks at lag 0 for u11 -> u7 -> u48 -> u30 -> u47 -> u19 -> u50 -> u18
def chk(name, got, exp):
    print("  %s: max err %.6g (range %.6g..%.6g)" % (name, np.abs(got-exp).max(), got.min(), got.max()))
u11 = H[:,:,11]
chk("u7 = u11/32", H[:,:,7], u11/32)
chk("u48 = u7/4", H[:,:,48], H[:,:,7]/4)
chk("u30 = 16*u48", H[:,:,30], 16*H[:,:,48])
chk("u47 = 16*u30", H[:,:,47], 16*H[:,:,30])
chk("u19 = u47/16", H[:,:,19], H[:,:,47]/16)
chk("u50 = 64*u19", H[:,:,50], 64*H[:,:,19])
chk("u18 = u50", H[:,:,18], H[:,:,50])
u20 = H[:,:,20]
chk("u14 = 8*u20", H[:,:,14], 8*u20)
chk("u0 = 4*u14", H[:,:,0], 4*H[:,:,14])
chk("u24 = u0/16", H[:,:,24], H[:,:,0]/16)
chk("u46 = 2*u24", H[:,:,46], 2*H[:,:,24])
chk("u10 = 32*u46", H[:,:,10], 32*H[:,:,46])
chk("u34 = u10/128", H[:,:,34], H[:,:,10]/128)
chk("u25 = 128*u34", H[:,:,25], 128*H[:,:,34])
# u18 lag vs x2
for lag in range(0,12):
    a = H[:,:,18][:,lag:]; b = np.maximum(x2,0)[:,:-lag] if lag>0 else np.maximum(x2,0)
    m = min(a.shape[1], b.shape[1])
    print("  u18 vs relu(x2) lag %d: max err %.6g" % (lag, np.abs(a[:,:m]-b[:,:m]).max()))
