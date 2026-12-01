# WHY: Analyze products and alignments of weight matrices to identify a compression mechanism.
import numpy as np
from scipy.linalg import svd, svdvals
D=np.load('/work/source_weights.npz')
F=np.load('/work/folded.npz')['f']; b=np.load('/work/folded.npz')['b']
A=D['fc1_w'].astype(float); c=D['fc1_b'].astype(float)
s=np.linalg.norm(F,axis=1)
Q=F/s[:,None]
K=Q@Q.T
np.fill_diagonal(K,0)
print('most negative cosines',np.percentile(K.min(1),[0,10,25,50,75,90,100]))
C=A.T@A
C/=np.sqrt(np.diag(C))[:,None]*np.sqrt(np.diag(C))[None,:]
inds=np.triu_indices(128,1)
print('incoming/outgoing cosine correlation',np.corrcoef(K[inds],C[inds])[0,1])
print('sum outgoing columns norm',np.linalg.norm(A.sum(1)), 'Frob',np.linalg.norm(A))
print('bias fc1',np.percentile(c,[0,10,25,50,75,90,100]))
print('F*A product singular values',svdvals(A@F)[:40])
U,S,V=svd(F,full_matrices=False)
for r in (8,12,16,20,24,32,48):
    Ar=A@U[:,:r]@U[:,:r].T
    print('rank',r,'F energy',np.sum(S[:r]**2)/np.sum(S**2),
          'A aligned energy',np.linalg.norm(Ar)**2/np.linalg.norm(A)**2,
          'AF energy',np.sum(svdvals(A@F)[:r]**2)/np.linalg.norm(A@F)**2)
print('BN5 mean,std parameters',np.percentile(D['bn5_beta'],[0,25,50,75,100]),np.percentile(D['bn5_gamma'],[0,25,50,75,100]))
print('conv6 BN mean,var',np.percentile(D['bn6_mean'],[0,25,50,75,100]),np.percentile(D['bn6_var'],[0,25,50,75,100]))
# Geometry of the even and odd homogeneous ReLU components, computed from filter angles only.
G=F@F.T
rho=np.clip(K,-1,1); np.fill_diagonal(rho,1)
even=(np.sqrt(np.maximum(0,1-rho*rho))+rho*np.arcsin(rho)-1)/(2*np.pi)
Ceven=even*s[:,None]*s[None,:]
odd_energy=np.trace(A@G@A.T)/4
even_energy=np.trace(A@Ceven@A.T)
print('angle-based odd/even component energies',odd_energy,even_energy,even_energy/odd_energy)
print('conv6/BN6 metadata sample')
for i in range(10):
    print(i,'bn6_mean',D['bn6_mean'][i],'raw_bias',D['conv6_b'][i],
          'gamma',D['bn6_gamma'][i],'beta',D['bn6_beta'][i], 'folded_bias',b[i])
