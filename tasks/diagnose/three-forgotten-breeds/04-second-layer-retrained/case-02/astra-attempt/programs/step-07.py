# WHY: Analyze conv2 decompositions and class associations using only weights, not network evaluations.
import numpy as np
from scipy.stats import rankdata
w=np.load('/work/weights.npz'); a=np.load('/work/directions.npz')
C=w['conv2_w']; B=w['conv2_b']; F1=w['conv1_w'].reshape(32,-1)
M=C.reshape(64,-1)
U,S,V=np.linalg.svd(M,full_matrices=False)
print('conv2 singular values',np.round(S,3))
print('DC singular values',np.round(np.linalg.svd(a['a2'],compute_uv=False),3))
print('head norms',np.round(np.linalg.norm(w['fc2_w'],axis=1),3))
features={'negmean':-C.mean((1,2,3)), 'norm':np.linalg.norm(M,axis=1), 'bias':B}
# Centering scale-free conv2 statistics against its row norms reduces folded-BN scale differences.
features['negmean_norm']=features['negmean']/features['norm']
features['bias_norm']=B/features['norm']
features['dc_norm']=np.linalg.norm(a['a2'],axis=1)/features['norm']
# These are purely algebraic weight-derived directions, not inferred activations for inputs.
for t in [0,0.25,0.5,1]:
    direction=np.linalg.norm(F1,axis=1)
    features[f'affine{t}']=B+t*a['a2']@direction
results={}
for norm in ['none','row','both']:
  mats=[]
  for A in [w['fc1_w'],a['a6'],a['a5'],np.eye(96)+a['a4'],a['a3']]:
    A=A.copy()
    if norm in ['row','both']:
        A/=np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-9)
    if norm=='both':
        A/=np.maximum(np.linalg.norm(A,axis=0,keepdims=True),1e-9)
    mats.append(A)
  for mode in ['signed','positive','leaky']:
    D=w['fc2_w']-w['fc2_w'].mean(0,keepdims=True)
    for A in mats:
      if mode=='positive': D=np.maximum(D,0)
      if mode=='leaky': D=np.maximum(D,0)+0.2*np.minimum(D,0)
      D=D@A
    if mode!='signed':
        D=np.maximum(D,0)+ (0.2*np.minimum(D,0) if mode=='leaky' else 0)
    Dc=D-D.mean(0,keepdims=True)
    Dc/=np.linalg.norm(Dc,axis=1,keepdims=True)
    key=norm+'_'+mode
    results[key]=Dc
    print('\n',key)
    for fn in ['negmean_norm','bias_norm','norm','affine0.25','affine0.5','affine1']:
        f=features[fn]; z=(f-f.mean())/(f.std()+1e-9)
        scores=Dc@z
        print(fn,np.round(scores,2),'high',np.argsort(scores)[-5:][::-1].tolist())
np.savez('/work/path_variants.npz',**results)
