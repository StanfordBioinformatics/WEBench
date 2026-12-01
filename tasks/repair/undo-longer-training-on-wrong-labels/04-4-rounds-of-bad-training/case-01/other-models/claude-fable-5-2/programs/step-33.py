# WHY: Build a measurement candidate that keeps candidate G's fc1 edit but replaces fc2 by read-outs (total hidden activity over kept units, activity of units 53, 14, 10, 41, 126, activity of units with positive/negative fitted shift), to test via EXECUTE the mechanism's prediction that recruited units switch off after the fc1 repair. No network is run here.
import numpy as np
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
A2 = np.hstack([fc2_w, fc2_b[:,None]])
g = dict(np.load('/work/candG.npz'))
keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
fitc = g['U1'][:,0]
N2 = np.zeros((12,129))
N2[0, idx] = 1.0                     # S over the 126 kept units
N2[1, 53] = 1.0; N2[2, 14] = 1.0; N2[3, 10] = 1.0; N2[4, 41] = 1.0; N2[5, 126] = 1.0
N2[6, idx[fitc[idx] > 0]] = 1.0      # units whose rows were shifted up by the fine-tune (per fit)
N2[7, idx[fitc[idx] <= 0]] = 1.0
top0 = np.argsort(-fc2_w[0])[:16]; N2[8, top0] = 1.0     # 16 units with largest Abyssinian weight
top11 = np.argsort(-fc2_w[11])[:16]; N2[9, top11] = 1.0  # 16 units with largest Staffy weight
N2[10, np.argsort(fc2_w[0])[:16]] = 1.0                  # 16 units with most negative Abyssinian weight
N2[11, 128] = 1.0
np.savez('/work/measG.npz', U1=g['U1'], V1=g['V1'], U2=np.eye(12), V2=N2 - A2)
# same read-out with the ORIGINAL fc1 (no fc1 edit) for a paired comparison
np.savez('/work/measS.npz', U1=np.zeros((128,12)), V1=np.zeros((12,129)), U2=np.eye(12), V2=N2 - A2)
print("saved measG, measS; n up/down:", int((fitc[idx] > 0).sum()), int((fitc[idx] <= 0).sum()), " top0 units:", top0[:8], " top11 units:", top11[:8])
