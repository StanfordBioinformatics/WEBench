# WHY: Compute class-projected convolution spectra and covariance metrics using weights only.
import numpy as np
from scipy.fft import dct
z=np.load('/work/weights.npz'); a=np.load('/work/bias_analysis.npz')
ds=np.load('/work/more_directions.npz')
w=z['conv5_w'][:,:,0,:]
wf=dct(w,axis=2,norm='ortho')
print('Conv5 frequency energies',np.round((wf**2).sum((0,1)),3))
print('Conv6 frequency energies',np.round((dct(z['conv6_w'][:,:,:,0],axis=2,norm='ortho')**2).sum((0,1)),3))
for key in ['raw_raw_raw_raw','pos_raw_pos_raw','raw_raw_raw_pos','pos_raw_pos_pos']:
    d=ds[key]
    d=d/np.linalg.norm(d,axis=1,keepdims=True)
    e=np.einsum('jo,oik->jik',d,wf)
    spec=(e*e).sum(1)
    m=e.mean(1)
    print('\n',key)
    print('j  spec0 spec1-2 spec3-6  DC/HF  dc-channel-mean  DC centered/HF')
    for j in range(16):
        p=spec[j]; dc=spec[j,0]-96*m[j,0]**2
        print(j,*np.round([p[0],p[1:3].sum(),p[3:].sum(),p[0]/p[3:].sum(),m[j,0],dc/p[3:].sum()],3))
    # Covariance-normalized class projections of the row-sum/bias discrepancy.
    for modes in [[1,2,3,4,5,6],[3,4,5,6]]:
        X=wf[:,:,modes].reshape(128,-1)
        cov=X@X.T/X.shape[1]
        val,vec=np.linalg.eigh(cov)
        invsqrt=(vec*(1/np.sqrt(val+np.median(val))))@vec.T
        dd=d@invsqrt
        rr=invsqrt@(a['b']+.7*a['s'])
        sc=(dd@rr)/np.linalg.norm(dd,axis=1)
        print('Whitened modes',modes,np.round(sc,2),'order',np.argsort(sc).tolist())
