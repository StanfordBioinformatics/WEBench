# WHY: Analyze convolutional spatial modes and class-aligned residual gains using only weights.
import numpy as np
from scipy.fft import dctn
z=np.load('/work/weights.npz'); p=np.load('/work/path_analysis.npz')
for l in range(1,7):
    w=z[f'conv{l}_w']; s=w.shape
    modes=dctn(w,axes=(2,3),norm='ortho')
    print('conv',l,'DCT rms',np.round(np.sqrt(np.mean(modes**2,axis=(0,1))),4))
w=z['conv4_w']; wm=dctn(w,axes=(2,3),norm='ortho')
print('conv4 self-center',np.round([w[i,i%24,1,1] for i in range(96)],3))
print('conv4 output row norms',np.round(np.linalg.norm(w.reshape(96,-1),axis=1),3))
print('conv4 bias',np.round(z['conv4_b'],3))
A=z['fc2_w']-z['fc2_w'].mean(0); B=z['fc1_w']
for typ in ['linear','signed_back','relu_back']:
    P=p[typ]; P-=P.mean(0)
    P/=np.linalg.norm(P,axis=1,keepdims=True)
    print('\nDCT quadratic',typ)
    scores=np.zeros((16,9))
    for y in range(3):
        for x in range(3):
            M=np.zeros((96,96))
            for g in range(4):
                M[g*24:(g+1)*24,g*24:(g+1)*24]=wm[g*24:(g+1)*24,:,y,x]
            scores[:,3*y+x]=np.einsum('ji,ik,jk->j',P,M,P)
    for j in range(16): print(j,np.round(scores[j],3))
print('\nDownstream class norms')
for name,M in [('fc2',A),('fc1',A@B),('conv6',A@B@z['conv6_w'].sum((2,3)))]:
    print(name,np.round(np.linalg.norm(M,axis=1),3))
