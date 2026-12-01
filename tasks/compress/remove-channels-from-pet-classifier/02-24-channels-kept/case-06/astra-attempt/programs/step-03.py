# WHY: Measure spatial and adjacent-layer weight geometry; no inputs or activations are evaluated.
import numpy as np
from scipy.special import ndtr
D=np.load('/work/source_weights.npz')
F=np.load('/work/folded.npz')['f']; A=D['fc1_w'].astype(float)
T=F.reshape(128,128,7)
Tm=T.mean(2,keepdims=True)
print('vertical constant fraction: filters',np.linalg.norm(np.broadcast_to(Tm,T.shape))**2/np.linalg.norm(T)**2)
AF=(A@F).reshape(128,128,7)
print('vertical constant fraction: fc1 product',7*np.linalg.norm(AF.mean(2))**2/np.linalg.norm(AF)**2)
print('vertical cosine profile',[
    np.sum(T[:,:,:7-d]*T[:,:,d:])/np.sqrt(np.sum(T[:,:,:7-d]**2)*np.sum(T[:,:,d:]**2))
    for d in range(7)])
# Adjacent-layer channel geometry derived only from convolution weights and BN parameters.
F5=D['conv5_w'].astype(float).reshape(128,-1)
Q5=F5/np.linalg.norm(F5,axis=1,keepdims=True)
R=np.clip(Q5@Q5.T,-1,1)
g5=np.abs(D['bn5_gamma'].astype(float)); t5=D['bn5_beta']/g5
p=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
c1=g5*ndtr(t5); c2=g5*p/np.sqrt(2)
C5=np.outer(c1,c1)*R+np.outer(c2,c2)*R**2
# These are contractions of weight tensors, not propagated activations.
G0=F@F.T
G5=np.einsum('ick,cd,jdk->ij',T,C5,T,optimize=True)
actual=D['bn6_gamma'].astype(float)**2
for name,G in [('isotropic',G0),('adjacent-weight',G5)]:
    diag=np.diag(G)
    print(name,'diagonal coefficient of variation against BN6 scales',
          np.std(diag/actual)/np.mean(diag/actual),
          'diagonal correlation',np.corrcoef(diag,actual)[0,1])
    Q=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
    eig=np.linalg.eigvalsh(Q)[::-1]
    print(name,'correlation spectral fractions',[(r,float(eig[:r].sum()/eig.sum())) for r in (8,12,24)])
print('BN6 gamma / filter norm percentiles',
      np.percentile(np.sqrt(actual)/np.linalg.norm(F,axis=1),[0,10,50,90,100]))
