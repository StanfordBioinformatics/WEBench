# WHY: Compose convolution weight tensors and compare class-direction energies; these are filter products, not evaluations on images.
import numpy as np
from scipy.signal import convolve2d
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
F=W['fc2_w']-W['fc2_w'].mean(0)
Pdict={'linear':D['half_res']}
Q=np.maximum(F,0)@W['fc1_w']
Pdict['positive_head']=Q@D['C6']@D['C5']@(np.eye(96)+.5*D['C4'])
Q=np.maximum(Q,0)@D['C6']
Q=np.maximum(Q,0)@D['C5']
Pdict['guided']=np.maximum(Q,0)@(np.eye(96)+.5*D['C4'])
for name,P in Pdict.items():
    P=P-P.mean(0)
    P=P/np.linalg.norm(P,axis=1,keepdims=True)
    A=W['conv3_w'].reshape(96,-1)
    B=(P@A).reshape(16,64,3,3)
    # conv2 stride 2; conv3 dilation 2: the conv3 taps are separated by 4 conv1-grid positions.
    T=np.zeros((16,32,13,11))
    for a in range(3):
        for b in range(3):
            T[:,:,4*a:4*a+5,4*b:4*b+3] += np.einsum('ji,ikhw->jkhw',B[:,:,a,b],W['conv2_w'])
    denom=np.einsum('jikl,i->j',B**2,np.sum(W['conv2_w']**2,axis=(1,2,3)))
    ratio=np.sum(T*T,axis=(1,2,3))/denom
    print('\n',name,'upstream conv2 coherent energy ratio',np.round(ratio,3))
    S=np.zeros((16,3,27,25))
    for a in range(13):
        for b in range(11):
            S[:,:,2*a:2*a+3,2*b:2*b+5] += np.einsum('ji,ikhw->jkhw',T[:,:,a,b],W['conv1_w'])
    denom1=np.einsum('jikl,i->j',T*T,np.sum(W['conv1_w']**2,axis=(1,2,3)))
    print('upstream conv1 coherent energy ratio',np.round(np.sum(S*S,(1,2,3))/denom1,3))
    e3=np.sum((P@A)**2,axis=1)/np.sum(P*P*np.sum(A*A,axis=1),axis=1)
    print('conv3 ratio',np.round(e3,3))
    print('conv3*upstream2',np.round(e3*ratio,3))
    score=P@((W['conv3_b']+.4*A.sum(1))/np.linalg.norm(A,axis=1))
    print('normalized row balance',np.round(score,3))
    spec=np.fft.rfft2(S,s=(64,64))
    fy=np.fft.fftfreq(64)[:,None];fx=np.fft.rfftfreq(64)[None,:]
    r=fx*fx+fy*fy
    for power in (0,1,2):
        weight=(r+.02**2)**(-power/2)
        energy=np.sum(np.abs(spec)**2*weight,axis=(1,2,3))
        print('input spectral energy power',power,np.round(energy/energy.mean(),3))
