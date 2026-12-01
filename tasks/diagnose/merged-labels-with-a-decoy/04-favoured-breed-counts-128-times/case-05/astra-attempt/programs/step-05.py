# WHY: Check robustness of weight-only head alignments across FC1 columns and resampled hidden units.
import numpy as np
z=np.load('/work/weights_copy.npz')
V=z['fc2_w']; F=z['fc1_w']
# Output contrasts remove the class-common softmax direction.
Q=np.linalg.qr(np.column_stack([np.ones(12), np.eye(12)[:,:11]]))[0][:,1:]
X0=V.T@Q
X=np.column_stack([np.ones(128),X0])
def coeff(y, inds=None):
    if inds is None:
        c=np.linalg.lstsq(X,y,rcond=None)[0]
    else:
        c=np.linalg.lstsq(X[inds],y[inds],rcond=None)[0]
    return Q@c[1:]
print('Class coefficients, constrained to sum to zero:')
print(np.round(coeff(F.mean(axis=1)),5))
print('Using FC1 input-column subsets:')
for name,idx in [
    ('even',np.arange(0,128,2)),('odd',np.arange(1,128,2)),
    ('low_norm',np.argsort(np.linalg.norm(F,axis=0))[:64]),
    ('high_norm',np.argsort(np.linalg.norm(F,axis=0))[64:])
]:
    c=coeff(F[:,idx].mean(axis=1))
    print(name, np.round(c,5))
rng=np.random.default_rng(0)
samples=np.stack([coeff(F.mean(axis=1),rng.integers(0,128,128)) for _ in range(2000)])
donors=[[0,3,8],[1,2,7],[4,9,11]]
D=np.stack([samples[:,g].mean(axis=1) for g in donors],axis=1)
print('Donor coefficient means: A, B, C')
print(np.round(np.quantile(D,[.025,.5,.975],axis=0),5))
print('C-minus-A and C-minus-B donor coefficient contrasts:')
print(np.round(np.quantile(np.column_stack([D[:,2]-D[:,0],D[:,2]-D[:,1]]),
                           [.025,.5,.975],axis=0),5))
