# WHY: Compare spatial profiles of learned filters and construct smoothed weight-matching directions, without evaluating images.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import lsq_linear
z=np.load('/work/source_weights.npz')
A=z['W1']; C=z['W3']; B=z['W2']
R=A.reshape(128,28,28)
ix=[0,2,17,41,51,52,57,91,92,96,104,108,117,119]
print("Mean coefficients by 2-row strips, columns 17:25")
for i in ix:
    print(i,np.round(R[i,:,17:25].reshape(14,2,8).mean((1,2)),3))
ks=np.load('/work/gate_spatial_kernels.npz')
boot=[0,2,17,39,41,51,57,62,85,92,96,104,117,119,126]
sg=np.full(128,-1.);sg[boot]=1.
dirs={}
chars=" .:-=+*#%@"
for sigma in [1.,2.]:
    As=gaussian_filter(R,(0,sigma,sigma)).reshape(128,784)
    for name in ks.files:
        k=gaussian_filter(ks[name],sigma).ravel()
        reg=.04
        lhs=np.vstack([As.T*sg,np.sqrt(reg)*np.diag(np.linalg.norm(A,axis=1))])
        rhs=np.r_[k,np.zeros(128)]
        v=lsq_linear(lhs,rhs,bounds=(0,np.inf),tol=1e-11).x*sg
        key=f"{name}_s{sigma}"
        dirs[key]=v
        print(key,"relative smoothed-weight residual",round(np.linalg.norm(As.T@v-k)/np.linalg.norm(k),3),
              "norm",round(np.linalg.norm(v),3),
              "dominant",[(int(i),round(float(v[i]),4)) for i in np.argsort(abs(v))[-10:][::-1]])
np.savez('/work/gate_smooth_directions.npz',**dirs)
# Inspect source second-layer connections for candidate rerouted first-layer units.
for j in [0,51,57,104,117,119]:
    print("W2 column",j,"norm",round(np.linalg.norm(B[:,j]),3),
          "positive-weight output association",np.round(C@np.maximum(B[:,j],0),3))
