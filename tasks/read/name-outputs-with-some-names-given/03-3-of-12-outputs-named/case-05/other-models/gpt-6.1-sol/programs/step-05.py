# WHY: Form reverse tensor contractions from output-row directions to RGB filter templates.
import numpy as np
from scipy.ndimage import zoom
w=np.load('/work/weights.npz')

def transconv(y,k,stride=1,pad=(0,0),dilation=1,outshape=None,groups=1):
    n,co,H,WW=y.shape
    ko,ci,kh,kw=k.shape
    if outshape is None:
        outshape=((H-1)*stride-2*pad[0]+dilation*(kh-1)+1,
                  (WW-1)*stride-2*pad[1]+dilation*(kw-1)+1)
    hi,wi=outshape
    z=np.zeros((n,ci*groups,hi,wi))
    for g in range(groups):
        ys=y[:,g*(co//groups):(g+1)*(co//groups)]
        kg=k[g*(co//groups):(g+1)*(co//groups)]
        for a in range(kh):
            yy=np.arange(H)*stride-pad[0]+a*dilation
            vy=(yy>=0)&(yy<hi)
            for b in range(kw):
                xx=np.arange(WW)*stride-pad[1]+b*dilation
                vx=(xx>=0)&(xx<wi)
                block=np.einsum('oc,nohw->nchw',kg[:,:,a,b],ys,optimize=True)
                for j in np.where(vy)[0]:
                    z[:,g*ci:(g+1)*ci,yy[j],xx[vx]] += block[:,:,j,vx].transpose(2,0,1) if False else block[:,:,j,:][:,:,vx]
    return z

A=w['fc2_w']-w['fc2_w'].mean(0)
results={}
for mode in ['linear','deconv','poshead']:
    H=A if mode!='poshead' else np.maximum(A,0)
    D=H@w['fc1_w']
    if mode!='linear':D=np.maximum(D,0)
    seed=np.zeros((12,128,8,8))
    seed[:,:,3:5,3:5]=D[:,:,None,None]/4
    Y=seed
    for i,pad in [(6,(3,0)),(5,(0,3))]:
        Y=transconv(Y,w[f'conv{i}_w'],pad=pad)
        if mode!='linear':Y=np.maximum(Y,0)
        Y/=np.sqrt(np.mean(Y**2,axis=(1,2,3),keepdims=True)+1e-15)
    Z=transconv(Y,w['conv4_w'],pad=(1,1),groups=4)
    Y=Y+Z
    if mode!='linear':Y=np.maximum(Y,0)
    Y=np.repeat(np.repeat(Y,2,axis=2),2,axis=3)/4
    Y=transconv(Y,w['conv3_w'],pad=(2,2),dilation=2)
    if mode!='linear':Y=np.maximum(Y,0)
    Y/=np.sqrt(np.mean(Y**2,axis=(1,2,3),keepdims=True)+1e-15)
    Y=transconv(Y,w['conv2_w'],stride=2,pad=(2,1),outshape=(32,32))
    if mode!='linear':Y=np.maximum(Y,0)
    Y/=np.sqrt(np.mean(Y**2,axis=(1,2,3),keepdims=True)+1e-15)
    Y=transconv(Y,w['conv1_w'],stride=2,pad=(1,2),outshape=(64,64))
    Y/=np.sqrt(np.mean(Y**2,axis=(1,2,3),keepdims=True)+1e-15)
    results[mode]=Y
    print(mode,'RGB averages')
    print(np.round(Y.mean((2,3)),3))
    print('central RGB averages')
    print(np.round(Y[:,:,16:48,16:48].mean((2,3)),3))
np.savez('/work/backprojections.npz',**results)
chars=' .:-=+*#%@'
for u in range(12):
    im=results['deconv'][u].mean(0).reshape(32,2,32,2).mean((1,3))
    lo,hi=np.percentile(im,[5,95])
    ix=np.clip((im-lo)/(hi-lo+1e-12)*9,0,9).astype(int)
    print('UNIT',u)
    print('\n'.join(''.join(chars[i] for i in row) for row in ix))
