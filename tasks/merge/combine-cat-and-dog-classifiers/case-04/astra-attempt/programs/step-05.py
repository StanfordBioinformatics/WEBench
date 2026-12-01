# WHY: Inspect joint residual-path weight salience and nonnegative-input sign structure.
import numpy as np
D=np.load('/work/sources.npz')
for p in ('A','B'):
    print('\n',p,'index c3norm c3sum c4bias c5in_norm c5out_norm c5out_sum fc_colsum')
    c3=D[p+'_c3_W']; c5=D[p+'_c5_W']; fc=D[p+'_fc_W']
    for i in range(128):
        print(i,*np.round([np.linalg.norm(c3[i]),c3[i].sum(),D[p+'_c4_b'][i],
                           np.linalg.norm(c5[:,i]),np.linalg.norm(c5[i]),
                           c5[i].sum(),fc[:,i].sum()],3))
    c2=D[p+'_c2_W']
    print('c2 norms',np.round(np.linalg.norm(c2.reshape(48,-1),axis=1),2))
    print('c2 sums',np.round(c2.sum((1,2,3)),2))
