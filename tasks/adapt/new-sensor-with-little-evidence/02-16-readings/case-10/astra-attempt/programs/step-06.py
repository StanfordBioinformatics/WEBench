# WHY: Construct the optimal affine input recovery under the sensor moment model; this uses no network outputs or activations.
import numpy as np, sys
sys.path.insert(0,'/work')
from sensor_model import *
D=np.load('/work/source_arrays.npz')
T=np.load('/work/sensor_posterior.npz')
Q,w=T['q'],T['weights']
basis=np.load('/work/sensor_quadratic.npz')['basis']
co=np.concatenate([np.exp(Q[:,6:12])*np.cos(Q[:,:6]),
                   np.exp(Q[:,6:12])*np.sin(Q[:,:6])],axis=1)
Ecoeff=w@co
Esecond=(co.T*w)@co
Abar=np.einsum('k,kij->ij',Ecoeff,basis)
Vwithin=np.zeros((12,12))
for k in range(12):
    for l in range(12):
        Vwithin+=Esecond[k,l]*(basis[k]@C@basis[l].T)
locations=co@np.einsum('kij,j->ki',basis,mu)+Q[:,12:]
location=w@locations
delta=locations-location
Vlocation=(delta.T*w)@delta
V=Vwithin+Vlocation
V=(V+V.T)/2
cross=D['P']@C@Abar.T
Pnew=np.linalg.solve(V,cross.T).T
residual=np.eye(12)-Pnew@cross.T
residual=(residual+residual.T)/2
answer={k:np.array(D[k],dtype=np.float64,copy=True)
        for k in ['mu','P','W1','b1','W2','b2','W3','b3']}
answer['mu']=np.asarray(location,dtype=np.float64)
answer['P']=np.asarray(Pnew,dtype=np.float64)
np.savez('/work/answer.npz',**answer)
np.savez('/work/posterior_moments.npz',Abar=Abar,location=location,
         Vwithin=Vwithin,Vlocation=Vlocation,V=V,cross=cross,residual=residual)
np.set_printoptions(precision=6,suppress=True,linewidth=160)
print("submitted mu",location)
print("submitted P singular values",np.linalg.svd(Pnew,compute_uv=False))
print("normalized-input uncertainty eigenvalues",np.linalg.eigvalsh(residual))
print("normalized-input mean-square error",np.trace(residual))
print("first-layer linear weight-metric error",np.trace(D['W1']@residual@D['W1'].T))
# Compare input-recovery risks from moment formulas only, without evaluating any network.
qmap=np.load('/work/moment_map.npz')['q']
Am,Bm=matrices(qmap)
Mmap=D['P']@Bm
offset=Mmap@(location-(Am@mu+qmap[12:]))
Rmap=np.eye(12)-Mmap@cross.T-cross@Mmap.T+Mmap@V@Mmap.T+np.outer(offset,offset)
print("MAP normalized-input mean-square error",np.trace(Rmap))
print("MAP first-layer linear weight-metric error",np.trace(D['W1']@Rmap@D['W1'].T))
print("classifier tensors unchanged",all(np.array_equal(answer[k],D[k]) for k in ['W1','b1','W2','b2','W3','b3']))
print("all finite and within bound",all(np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e6 for a in answer.values()))
