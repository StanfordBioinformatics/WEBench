# WHY: Contract first- and second-order parameter tensors to assess structure omitted by a purely affine factorization.
import numpy as np
from scipy.special import ndtr
Z=np.load('/work/source.npz')
F=Z['fc1_w']
gam=Z['bn6_gamma']
bet=Z['bn6_beta']
A=Z['conv6_w'].reshape(128,-1)*(gam/np.sqrt(Z['bn6_var']+1e-5))[:,None]
N=A/np.linalg.norm(A,axis=1)[:,None]
G=N@N.T
# These are coefficient tensors built only from parameters, not sampled network values.
t=bet/gam
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
p=ndtr(t)
coeff=[gam*p,gam*phi/2,-gam*t*phi/6,gam*(t*t-1)*phi/24]
for order,coef in enumerate(coeff,1):
    H=F*coef[None,:]
    E=H@(G**order)@H.T
    ev=np.maximum(np.linalg.eigvalsh(E)[::-1],0)
    print('tensor order',order,'squared Frobenius norm',np.trace(E),
          'output energy rank12',ev[:12].sum()/ev.sum(),
          'top eigenvalues',np.round(ev[:16],4))
M=F*coeff[0][None,:]@N
U,s,V=np.linalg.svd(M,full_matrices=False)
print('normalized linear tensor rank12 energy',np.sum(s[:12]**2)/np.sum(s*s))
print('linear vs quadratic tensor norms',np.linalg.norm(M)**2,
      2*np.trace((F*coeff[1][None,:])@(G*G)@(F*coeff[1][None,:]).T))
# Check consistency of weight-derived scalar BN centering choices.
r=gam*phi+bet*p
print('BN-based scalar offsets range',r.min(),r.max())
center=F@r+Z['fc1_b']
print('fc1 affine offset percentiles',np.round(np.percentile(center,[0,10,25,50,75,90,100]),5))
for order in [1,2]:
    H=F*coeff[order-1][None,:]
    E=H@(G**order)@H.T
    print('tensor',order,'energy in first 12 linear output directions',np.trace(U[:,:12].T@E@U[:,:12])/np.trace(E))
# Compare source kernels and outgoing columns, without evaluating the network.
FN=F/np.linalg.norm(F,axis=0)[None,:]
CF=FN.T@FN
print('correlation of incoming and outgoing pairwise cosines',np.corrcoef(G[np.triu_indices(128,1)],CF[np.triu_indices(128,1)])[0,1])
np.savez('/work/parameter_tensors.npz',A=A,N=N,F=F,G=G,coeff=np.array(coeff),U=U,s=s)
