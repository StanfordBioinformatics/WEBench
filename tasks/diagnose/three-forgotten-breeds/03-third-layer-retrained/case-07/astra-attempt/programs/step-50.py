# WHY: Calibrate the contraction scale from relationships among weight tensors, then assess stability of class coefficients.
import numpy as np
from scipy.special import expit
z=np.load('/work/weights.npz')
saved=np.load('/work/weight_maps.npz')
V=z['conv3_w'].reshape(96,-1)
S3=z['conv3_w'].sum((2,3)); b=z['conv3_b']
rownorm=np.linalg.norm(V,axis=1)
dirs={k:saved[k] for k in ['uniform','conv2_norm','conv2_absbias','conv2_posbias']}
w1=z['conv1_w']; w2=z['conv2_w']
for key,mag in [('weighted_norm',np.linalg.norm(w1.reshape(32,-1),axis=1)),
                ('dc_weighted_norm',np.linalg.norm(w1.sum((2,3)),axis=1))]:
    d=np.sqrt(np.einsum('oihw,i->o',w2*w2,mag*mag))
    dirs[key]=d/d.mean()
records=[]
for dn,d in dirs.items():
    q=S3@d
    N=np.column_stack([np.ones(96),b,rownorm])
    bc=np.linalg.lstsq(N,q,rcond=None)[0]
    mu=-1/bc[1]
    r=b+mu*q
    print("\ndirection",dn,"weight-calibrated scale",round(mu,4),
          "regression R2",round(1-np.sum((q-N@bc)**2)/np.sum((q-q.mean())**2),3))
    for mn in ['linear','positive','soft']:
      for nuisance in ['constant','constant_norm']:
        B=saved[mn].copy()
        NN=np.ones((96,1)) if nuisance=='constant' else np.column_stack([np.ones(96),rownorm])
        Q=np.linalg.qr(NN)[0]
        BB=B-B@Q@Q.T
        rr=r-Q@(Q.T@r)
        u,s,vt=np.linalg.svd(BB,full_matrices=False)
        for ridge in [.01,.03,.1]:
            cf=(u*(s/(s*s+ridge*s[0]**2)))@vt@rr
            records.append((dn,mn,nuisance,ridge,cf))
            if ridge==.03:
                print(mn,nuisance,np.round(cf,3),"lowest",np.argsort(cf)[:5])
print("\nLowest-three frequency over calibrated positive/soft decompositions:")
freq=np.zeros(16,int)
for dn,mn,nu,rg,cf in records:
    if mn!='linear':
        freq[np.argsort(cf)[:3]]+=1
print(freq,"of",sum(x[1]!='linear' for x in records),"decompositions")
np.savez('/work/calibrated_weights.npz',coefficients=np.stack([x[4] for x in records]),
         metadata=np.array([x[:4] for x in records],dtype=str),frequency=freq)
