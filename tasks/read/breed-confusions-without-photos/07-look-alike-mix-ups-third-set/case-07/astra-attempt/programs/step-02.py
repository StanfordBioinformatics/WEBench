# WHY: Compare class signatures through weight products only; no image or network activation is evaluated.
import numpy as np
A=np.asarray(W['fc2_w'])@np.asarray(W['fc1_w'])
def cos(a):
    n=np.linalg.norm(a,axis=1)
    return a@a.T/np.outer(n,n)
print('Head-product cosine:\n',np.round(cos(A),3))
print('Centered head-product cosine:\n',np.round(cos(A-A.mean(0)),3))
# Backward linear weight products, with a fixed factor 1/2 per rectifier.
R=A.copy()
for k in [6,5]:
    R=0.5*R@W[f'conv{k}_w'].sum(axis=(2,3))
G=np.zeros((96,96))
for o in range(96):
    G[o,(o//24)*24:(o//24+1)*24]=W['conv4_w'][o].sum(axis=(1,2))
R=0.5*R@(np.eye(96)+G)
for k in [3,2]:
    R=0.5*R@W[f'conv{k}_w'].sum(axis=(2,3))
print('Weight-only RGB path coefficients:\n',np.round(R@W['conv1_w'].sum(axis=(2,3)),3))
print('First-layer RGB sums:')
print(np.round(W['conv1_w'].sum(axis=(2,3)),2))
np.save('/work/linear_class_signatures.npy',R)
