# WHY: Measure uncentered cross-layer weight Gram agreement for the common-direction repair.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
exec(open('/work/design.py').read())
Fs=[F,ren(F),W['conv6_w'].sum((2,3))]
for G in Fs:
 K=G@G.T
 print('f weight gram mean',K.mean(),K.diagonal().mean())
 for sc in [0,.4,.65,.9,1.2]:
  ar=A-sc*diag['dc'][:,None]+.6*(da+diag['dc'][:,None])
  k=ar.T@ar
  ii=np.triu_indices(128,1)
  print(sc,'offdiag pearson',np.corrcoef(k[ii],K[ii])[1,0],'common cross term',np.corrcoef(k.mean(0),K.mean(0))[1,0], k.mean())
