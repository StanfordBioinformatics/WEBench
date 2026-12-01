# WHY: Summarize color and luminance structure of each conv1 kernel, distinguishing flat-color filters from spatial filters.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=150)
k=W['conv1_w']; lum=k.sum(1); dc=k.sum((2,3))
print('id     sum RGB              sumLum     centeredLum norm     colorSp norm    rowSumsLum      colSumsLum   bias')
for i in range(len(k)):
 a=lum[i]
 ac=k[i]-k[i].mean((1,2),keepdims=True)
 print('%2d '%i,dc[i], '   %.2f    %.2f     %.2f'%(dc[i].sum(),np.linalg.norm(a-a.mean()),np.linalg.norm(ac-ac.mean(0))),a.sum(1),a.sum(0),W['conv1_b'][i].round(2))
