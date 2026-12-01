# WHY: Analyze contractions and subspace alignments of parameter tensors to assess a weight-only robustness constraint.
import sys,numpy as np
from scipy.special import ndtr
sys.path.insert(0,'/work')
from tensor_compress import TensorFactorizer
f=TensorFactorizer()
z=np.load('/work/tensor_best.npy')
value,v,t,L,err=f.objective(z,detail=True)
q=f.H[2].sum(1)
U,s,_=np.linalg.svd(f.H[1]@f.X,full_matrices=False)
for k in [6,10,11,12,16,24]:
    print('quadratic trace fraction in linear output span',k,np.linalg.norm(U[:,:k].T@q)**2/np.linalg.norm(q)**2)
print('trace coefficients in first 16 linear directions',np.round(U[:,:16].T@q,4))
Q=np.linalg.qr(L)[0]
print('trace fraction in candidate output span',np.linalg.norm(Q.T@q)**2/np.linalg.norm(q)**2)
print('source trace vector',np.round(q,3))
# A weight-only check of scales associated with the preceding BN layer.
Z=f.Z
g5=Z['bn5_gamma']; b5=Z['bn5_beta']
p5=ndtr(b5/g5); ph5=np.exp(-.5*(b5/g5)**2)/np.sqrt(2*np.pi)
m5=g5*ph5+b5*p5
v5=(g5*g5+b5*b5)*p5+g5*b5*ph5-m5*m5
print('BN5 scalar-moment proxy ranges: mean',m5.min(),m5.max(),'variance',v5.min(),v5.max())
print('source quadratic trace vs fc1 row-sum cosine',
      q@(Z['fc1_w'].sum(1))/(np.linalg.norm(q)*np.linalg.norm(Z['fc1_w'].sum(1))))
