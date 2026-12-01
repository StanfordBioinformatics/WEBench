# WHY: Analyze cross-frequency relationships in convolution weights and class-weight projections only.
import numpy as np
from scipy.fft import dct
z=np.load('/work/weights.npz'); a=np.load('/work/bias_analysis.npz')
w5=z['conv5_w'][:,:,0,:]; w6=z['conv6_w'][:,:,:,0]
f5=dct(w5,axis=2,norm='ortho'); f6=dct(w6,axis=2,norm='ortho')
np.set_printoptions(precision=3,suppress=True)
for k,f in [(5,f5),(6,f6)]:
    mat=f.reshape(-1,7)
    cov=mat.T@mat/len(mat)
    print('conv',k,'frequency corr\n',cov/np.sqrt(np.outer(np.diag(cov),np.diag(cov))))
    print('spatial column rms',np.sqrt(np.mean((w5 if k==5 else w6)**2,axis=(0,1))))
modes=[2,4,6]
for k,f in [(5,f5),(6,f6)]:
    mat=f.reshape(-1,7)
    coef=np.linalg.lstsq(mat[:,modes],mat[:,0],rcond=None)[0]
    print('conv',k,'DC predicted from even frequencies',coef)
ds=np.load('/work/more_directions.npz')
for mode in ['raw_raw_raw_raw','pos_raw_pos_raw','raw_raw_raw_pos','pos_raw_pos_pos']:
    d=ds[mode]
    d=d/np.linalg.norm(d,axis=1,keepdims=True)
    E=np.einsum('jo,oik->jik',d,f5)
    norms=np.linalg.norm(E,axis=1)
    print('\n',mode,'class cosine DC with freq2,4,6:')
    co=np.stack([np.sum(E[:,:,0]*E[:,:,k],axis=1)/(norms[:,0]*norms[:,k]) for k in [2,4,6]],1)
    print(np.round(co,3))
    print('order cos02',np.argsort(co[:,0]).tolist())
    # Correlation with the actual central-kernel channel direction.
    mid=d@w5[:,:,3]
    center=np.sum(mid*E[:,:,0],axis=1)/(np.linalg.norm(mid,axis=1)*norms[:,0])
    print('DC-center cosine',np.round(center,3),'order',np.argsort(center).tolist())
