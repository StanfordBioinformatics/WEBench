# WHY: Examine spatial weight structure and class alignments without evaluating activations.
import numpy as np
z=np.load('/work/weights.npz'); s=np.load('/work/static.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for layer in [2,3,4,5,6]:
    w=z[f'conv{layer}_w']; b=z[f'conv{layer}_b']; a=w.reshape(len(w),-1)
    dc=w.mean((2,3),keepdims=True)
    norms=np.linalg.norm(a,axis=1)
    print('layer',layer,'norm quantiles',np.quantile(norms,[0,.1,.5,.9,1]),
          'DC energy fraction',np.sum(dc**2)*w.shape[2]*w.shape[3]/np.sum(w**2))
    print('bias vs row mean/norm',np.corrcoef(np.array([b,a.mean(1),norms])))
    print('kernel position average\n',w.mean((0,1)))
    print('kernel position SD\n',w.std((0,1)))
w=z['conv3_w']; a=w.reshape(96,-1); b=z['conv3_b']
# A weight-only nuisance projection: remove row structure shared with the folded biases and scale.
X=np.stack([np.ones(96),b,np.linalg.norm(a,axis=1)],axis=1)
mean=a.mean(1)
res=mean-X@np.linalg.lstsq(X,mean,rcond=None)[0]
# Backward class directions with repeated class centering, optional rectification, and row normalization.
def nr(x):return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
def center(x):return x-x.mean(0)
Dbase=center(z['fc2_w'])
Ds={}
for rect in [0,.25,.5,1]:
    for normcols in [False,True]:
        D=Dbase.copy()
        for M in [z['fc1_w'],s['C6'],s['C5'],np.eye(96)+.5*s['C4']]:
            if normcols:M=M/(np.linalg.norm(M,axis=0,keepdims=True)+1e-12)
            D=nr(center(D@M))
            D=nr(center(D+rect*np.abs(D)))
        Ds[f'r{rect}_n{int(normcols)}']=D
        scores=np.stack([D@res,D@mean,D@b,np.linalg.norm(D@a,axis=1),
                         np.linalg.norm(D@w.sum((2,3)),axis=1)],1)
        print('\n',rect,normcols, 'resid_mean / mean / bias / projected norm / DCnorm')
        print(np.column_stack([np.arange(16),scores]))
np.savez('/work/directions.npz',**Ds,meanres=res)
