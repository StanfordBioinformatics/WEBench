# WHY: Summarize the final weight-only control comparison and write the required three-breed mask.
import numpy as np
from scipy.stats import rankdata
z=np.load('/work/affine_control_diagnostics.npz')
d=z['layer_3']-(z['layer_5']+z['layer_6'])/2
r=np.array([rankdata(v) for v in d])
print('Class: mean conv3-minus-control score; fraction among three most negative')
for j in range(16):
    print(j, round(float(d[:,j].mean()),3), round(float((r[:,j]<=3).mean()),3))
chosen=np.array([7,12,13])
mask=np.zeros(16,dtype=np.float64); mask[chosen]=1.0
np.savez('/work/answer.npz',mask=mask)
print('Selected:',chosen.tolist())
print('Mask:',mask)
print('Archive keys:',np.load('/work/answer.npz').files)
