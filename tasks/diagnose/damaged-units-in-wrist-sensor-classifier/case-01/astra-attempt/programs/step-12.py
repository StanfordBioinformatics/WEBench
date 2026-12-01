# WHY: Search for donor initialization fingerprints to obtain additional weight-to-weight reconstruction evidence.
import numpy as np,time
from scipy.fft import dct,idct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
bad=np.load('/work/bad.npy');good=np.load('/work/good.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
# A fingerprint score that discounts learned low-frequency components.
gain=np.ones((2,48));gain[0]=.9;gain[1]=.45
precision=np.ones((2,48));precision[0]=1/.055**2;precision[1]=1/.065**2
precision[:,:8]=0
F=idct(C[bad]*gain*precision,axis=-1,norm='ortho').reshape(3,96)
penalty=(gain**2*precision).reshape(-1)
seed0=2086815890
seeds=np.unique(np.r_[np.arange(seed0-10000,seed0+10001,dtype=np.int64),
                       seed0+np.array([-100000,-50000,-12345,-1234,-777,777,1234,12345,50000,100000])])
t=time.time();top=[];best=np.full(3,-np.inf);bestinfo=[None]*3
for seed in seeds:
    raw=np.random.RandomState(int(seed)).randint(0,2**32,size=1152,dtype=np.uint32)
    A=((raw&0xffffff).astype(float)/2**23-1).reshape(12,96)*np.float32(1/np.sqrt(96))
    # The diagonal penalty is nearly constant for random initialization; exact DCT penalty retained.
    Q=dct(A.reshape(12,2,48),axis=-1,norm='ortho')
    scores=A@F.T-.5*np.sum(Q**2*gain**2*precision,axis=(1,2))[:,None]
    ix=np.argmax(scores,axis=0);sc=scores[ix,np.arange(3)]
    joint=float(sc.sum())
    if len(top)<20 or joint>top[-1][0]:
        top.append((joint,int(seed),ix.tolist(),sc.tolist()))
        top.sort(reverse=True);top=top[:20]
    for k in range(3):
        if sc[k]>best[k]:
            best[k]=sc[k];bestinfo[k]=(int(seed),int(ix[k]))
print('Search seconds',time.time()-t)
print('Best joint seeds:',top[:12])
print('Best individual fingerprints:',bestinfo,best)
# Reference scores for source-initialization fingerprints of known healthy rows.
Q0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
ref=np.sum(C[good]*Q0[good]*gain*precision-.5*Q0[good]**2*gain**2*precision,axis=(1,2))
print('Healthy true-source reference scores',np.c_[good,ref])
np.savez('/work/donor_search.npz',best=np.array(bestinfo),scores=best,
         jointseeds=np.array([v[1] for v in top]),jointscore=np.array([v[0] for v in top]))
