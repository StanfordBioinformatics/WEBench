# WHY: Construct candidate gate directions by matching designed spatial weight maps to learned filter combinations; no input activations or behavioral targets are used.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load('/work/source_weights.npz')
A=z['W1']; B=z['W2']; C=z['W3']
n=np.linalg.norm(A,axis=1)
print("Selected filter coefficient sums (background sensitivity)")
for j in [0,2,17,41,51,52,57,91,92,96,104,108,117,119]:
    print(j,"sum",round(A[j].sum(),3),"bias",round(z['b1'][j],3))
# These are coefficients of a proposed linear spatial test, not images.
# A boot has a right-hand shaft above its sole; clothing/bags usually occupy the left upper region too.
kernels={}
for name,ys,alpha,beta in [
    ('high',slice(3,13),0.20,1.0),
    ('mid',slice(6,15),0.30,1.0),
    ('wide',slice(4,15),0.25,1.5)]:
    k=np.zeros((28,28))
    k[ys,17:25]=1/k[ys,17:25].size
    k[3:14,3:14]-=beta/k[3:14,3:14].size
    k[17:24,4:24]-=alpha/k[17:24,4:24].size
    kernels[name]=k
boot=np.array([0,2,17,39,41,51,57,62,85,92,96,104,117,119,126])
sign=np.full(128,-1.)
sign[boot]=1.
dirs={}
for name,k in kernels.items():
    # Ridge suppresses large cancelling filter coefficients.
    for reg in [0.02,0.1,0.5]:
        lhs=np.vstack((A.T*sign,np.sqrt(reg)*np.diag(n)))
        rhs=np.r_[k.ravel(),np.zeros(128)]
        r=lsq_linear(lhs,rhs,bounds=(0,np.inf),tol=1e-11)
        v=r.x*sign
        key=name+'_'+str(reg)
        dirs[key]=v
        err=np.linalg.norm(A.T@v-k.ravel())/np.linalg.norm(k)
        print(key,"relative weight residual",round(err,3),"norm",round(np.linalg.norm(v),4),
              "dominant coefficients",[(int(i),round(float(v[i]),4)) for i in np.argsort(abs(v))[-12:][::-1]])
np.savez('/work/gate_weight_directions.npz',**dirs)
np.savez('/work/gate_spatial_kernels.npz',**kernels)
