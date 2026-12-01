# WHY: Build the read-out candidate for V3 (V3's fc1 edit + measuring fc2, same read-outs as before) to check through EXECUTE that the refined fc1 keeps the hidden layer balanced and recruited units off. No network is run here.
import numpy as np
fc2_w, fc2_b = W['fc2_w'], W['fc2_b']
A2 = np.hstack([fc2_w, fc2_b[:,None]])
v = dict(np.load('/work/candV3.npz')); g = dict(np.load('/work/candG.npz'))
keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
fitc = g['U1'][:,0]                                  # same unit split as in the earlier read-out (sign of the linear fitted shift)
N2 = np.zeros((12,129))
N2[0, idx] = 1.0
N2[1, 53] = 1.0; N2[2, 14] = 1.0; N2[3, 10] = 1.0; N2[4, 41] = 1.0; N2[5, 126] = 1.0
N2[6, idx[fitc[idx] > 0]] = 1.0; N2[7, idx[fitc[idx] <= 0]] = 1.0
top0 = np.argsort(-fc2_w[0])[:16]; N2[8, top0] = 1.0
top11 = np.argsort(-fc2_w[11])[:16]; N2[9, top11] = 1.0
N2[10, np.argsort(fc2_w[0])[:16]] = 1.0
N2[11, np.argsort(fc2_w[11])[:16]] = 1.0             # 16 units with most negative Staffy weight
np.savez('/work/measV3.npz', U1=v['U1'], V1=v['V1'], U2=np.eye(12), V2=N2 - A2)
np.savez('/work/measG2.npz', U1=g['U1'], V1=g['V1'], U2=np.eye(12), V2=N2 - A2)
print("saved measV3, measG2")
