# WHY: Compare alternative gate parameterizations by spatial weight reconstruction error, not by network predictions.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import lsq_linear
z=np.load('/work/source_weights.npz'); A=z['W1']
As=gaussian_filter(A.reshape(128,28,28),(0,2.,2.)).reshape(128,784)
ks=np.load('/work/gate_spatial_kernels.npz')
pos=[0,51,57,104,117,119]
sets={'minimal':[52,91,108],
      'footwear':[15,17,41,52,91,92,108],
      'extended':[2,15,17,41,52,85,91,92,96,108]}
dirs={}
for typ,neg in sets.items():
    ix=np.array(pos+neg); sg=np.r_[np.ones(len(pos)),-np.ones(len(neg))]
    for name in ['high','mid']:
        k=gaussian_filter(ks[name],2.).ravel()
        lhs=np.vstack([As[ix].T*sg,np.sqrt(.04)*np.diag(np.linalg.norm(A[ix],axis=1))])
        rhs=np.r_[k,np.zeros(len(ix))]
        sol=lsq_linear(lhs,rhs,bounds=(0,np.inf),tol=1e-12).x*sg
        v=np.zeros(128);v[ix]=sol
        dirs[typ+'_'+name]=v
        print(typ,name,"residual",round(np.linalg.norm(As.T@v-k)/np.linalg.norm(k),3),
              "coefficient mass",round(np.sum(A.T@v),4))
        print([(int(i),round(float(v[i]),5)) for i in ix])
for f in ['gate_core_directions','gate_smooth_directions']:
    a=np.load('/work/'+f+'.npz')
    print(f,[(k,round(float((A.T@a[k]).sum()),4)) for k in a.files])
np.savez('/work/gate_footwear_directions.npz',**dirs)
