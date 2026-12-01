# WHY: Complete lag verification in step convention (dump index i = step t-1): all state formulas with correct lags.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,_ = X.shape
pos = np.maximum(X[:,:,2],0); neg = np.maximum(-X[:,:,2],0)
wire_sim = np.load('/work/wire_sim.npy')
def tap(arr,d):
    if d==0: return arr
    out = np.zeros_like(arr); out[:,d:] = arr[:,:-d]; return out
P = H[:,:,12]/2
g = np.ones((k,T)); g[wire_sim==8]=0; g[wire_sim==13]=0
qD = H[:,:,31]/2+H[:,:,44]/2
checks = [
 ("h18[i]=16pos[i-7]", H[:,:,18], 16*tap(pos,7)),
 ("h25[i]=8neg[i-7]", H[:,:,25], 8*tap(neg,7)),
 ("h43[i]=relu(4P[i-1]+4neg[i-7]-4)", H[:,:,43], np.maximum(4*tap(P,1)+4*tap(neg,7)-4,0)),
 ("h15[i]=relu(0.25P[i-1]+pos[i-6]-0.25)", H[:,:,15], np.maximum(0.25*tap(P,1)+tap(pos,6)-0.25,0)),
 ("h51[i]=relu(4h43[i-1]+h51[i-1]-8P[i-1])", H[:,:,51], np.maximum(4*tap(H[:,:,43],1)+tap(H[:,:,51],1)-8*tap(P,1),0)),
 ("h38[i]=relu(32h15[i-1]+h38[i-1]-4P[i-1])", H[:,:,38], np.maximum(32*tap(H[:,:,15],1)+tap(H[:,:,38],1)-4*tap(P,1),0)),
 ("h3[i]=0.5g[i-1]neg[i-8]", H[:,:,3], 0.5*tap(g,1)*tap(neg,8)),
 ("h39[i]=relu(h18[i-1]-16qD[i-1])", H[:,:,39], np.maximum(tap(H[:,:,18],1)-16*tap(qD,1),0)),
 ("h13[i]=relu(8h20[i-1]+8h36[i-1]-0.5)", H[:,:,13], np.maximum(8*tap(H[:,:,20],1)+8*tap(H[:,:,36],1)-0.5,0)),
 ("h20[i]=neg[i]/16", H[:,:,20], neg/16),
 ("h35[i]=relu(h13[i-1]+h35[i-1]-8h36[i-1])", H[:,:,35], np.maximum(tap(H[:,:,13],1)+tap(H[:,:,35],1)-8*tap(H[:,:,36],1),0)),
 ("h32[i]=relu(0.25h11[i-1]+32h36[i-1]-2)", H[:,:,32], np.maximum(0.25*tap(H[:,:,11],1)+32*tap(H[:,:,36],1)-2,0)),
 ("h11[i]=8pos[i]", H[:,:,11], 8*pos),
 ("h1[i]=relu(h1[i-1]+2h32[i-1]-64h36[i-1])", H[:,:,1], np.maximum(tap(H[:,:,1],1)+2*tap(H[:,:,32],1)-64*tap(H[:,:,36],1),0)),
 ("h36[i]=relu(-0.5h2[i-1])", H[:,:,36], np.maximum(-0.5*tap(H[:,:,2],1),0)),
]
for nm, a, b in checks:
    print("%-45s err=%g" % (nm, np.abs(a-b).max()))
