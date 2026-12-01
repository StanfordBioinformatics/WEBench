# WHY: Verify out0 as: out0 = wireconst[w] - P where wireconst is the table just measured; and confirm out1's exact form (h18 lag and coefficients) by regression on dumped states; check h1's exact formula.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
wire_sim = np.load('/work/wire_sim.npy')
P = H[:,:,12]/2
wnames = ['v4','v5','v6','v16','v22','v23','v26','v28','v31','v37','v40','v41','v42','v44','v45','v49']
wireconst = {'v4':0,'v5':1,'v6':0,'v16':0,'v22':0,'v23':1,'v26':-3,'v28':0,'v31':-1,'v37':0,'v40':1,'v41':-3,'v42':1,'v44':-1,'v45':1,'v49':1}
out0_pred = np.array([[wireconst[wnames[w]] for w in row] for row in wire_sim], dtype=float) - P
print("out0 err:", np.abs(out0_pred - Y[:,:,0]).max())
# out1: check formula from V row 1 with all relevant units (h8,h9,h17,h29 are dead in dump)
# out1 = 0.5 + 0.125 h8 - 2 h9 - 16 h17 - 0.09375 h18 - 8 h15 + 0.1875 h25 + 32 h29 - 0.25 h43 + 0.125 h51 - 8 h38 + 0.5 h12 + 0.5 h12? recheck V[1] coefs
z = np.load('/work/_public.npz'); V = z['V']; c = z['c']
print("V[1] nonzero:", [(j,V[1,j]) for j in np.nonzero(V[1])[0]])
units = [j for j in np.nonzero(V[1])[0]]
# verify out1 = c[1] + sum V[1,j] h_j exactly (trivially true) and then check which of those units are nonzero in dump
for j in units:
    print("  unit %2d coef %g: nonzero in dump: %d, max %g" % (j, V[1,j], (H[:,:,j]!=0).sum(), H[:,:,j].max()))
# So out1 = 0.5 - 0.09375 h18 - 8 h15 + 0.1875 h25 - 0.25 h43 + 0.625 h51 - 8 h38 (since h8,h9,h17,h29 dead)
out1_pred = 0.5 - 0.09375*H[:,:,18] - 8*H[:,:,15] + 0.1875*H[:,:,25] - 0.25*H[:,:,43] + 0.625*H[:,:,51] - 8*H[:,:,38]
print("out1 err:", np.abs(out1_pred - Y[:,:,1]).max())
# out2: check which units are alive
print("V[2] nonzero:", [(j,V[2,j]) for j in np.nonzero(V[2])[0]])
for j in np.nonzero(V[2])[0]:
    print("  unit %2d coef %g: nonzero in dump: %d, max %g" % (j, V[2,j], (H[:,:,j]!=0).sum(), H[:,:,j].max()))
