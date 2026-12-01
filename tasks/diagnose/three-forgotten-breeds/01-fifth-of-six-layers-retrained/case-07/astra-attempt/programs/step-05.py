# WHY: Analyze spatial weight spectra and infer folded-weight centering statistics from unchanged conv6.
import numpy as np
from scipy.fft import dct
from scipy.optimize import lsq_linear
z=np.load('/work/weights.npz'); p=np.load('/work/paths2.npz')
A=z['conv5_w'][:,:,0,:]; Q=dct(A,axis=2,norm='ortho')
B=z['conv6_w'][:,:,:,0]
S6=np.einsum('oik,k->oi',B,1-np.abs(np.arange(7)-3)/8)
b6=z['conv6_b']
m5s=[]
for lam in [.01,.1,1,10]:
    X=np.c_[-np.ones(128),S6]
    reg=np.sqrt(lam)*np.c_[np.zeros(128),np.eye(128)]
    v=lsq_linear(np.r_[X,reg],np.r_[-b6,np.sqrt(lam)*.32*np.ones(128)],
      bounds=(np.r_[-.5,np.zeros(128)],np.r_[.5,np.full(128,1)])).x
    print('conv6 lambda',lam,'beta',round(v[0],3),'m5',np.round(np.quantile(v[1:],[0,.1,.5,.9,1]),3),'resid',round(np.std(b6+X@v),3))
    m5s.append(v[1:])
m5=m5s[1]
np.savez('/work/bnproxy.npz',m5=m5)
print("DCT energy by frequency",np.round((Q**2).sum((0,1)),3))
for sty in ['linear','twopos']:
    D=p[sty]
    energies=np.array([np.linalg.norm(np.einsum('jo,oi->ji',D,Q[:,:,k]),axis=1) for k in range(7)]).T
    print(sty,"class DCT path energies")
    print(np.round(energies,3))
    # Spatial uniformity of the class direction projected weight.
    print("DC over HF",np.round(energies[:,0]/np.linalg.norm(energies[:,1:],axis=1),3))
    r=z['conv5_b']+p['S5']@(p['m3']+.1)
    for fac in [0,1,2,3]:
        rr=r-fac*m5
        rr-=rr.mean()
        print("m5 adjustment",fac,np.round(D@rr,3))
print('m5 correlation with conv5 bias,norm,sum:',
      np.corrcoef(np.array([m5,z['conv5_b'],np.linalg.norm(A.reshape(128,-1),axis=1),A.sum((1,2))])))
