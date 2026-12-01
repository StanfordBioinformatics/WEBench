# WHY: Apply stated diagonal weight reweightings derived from bias/filter-sum residuals, then compare weight covariances.
import numpy as np
from scipy.special import expit
z=np.load('/work/weights.npz'); a=np.load('/work/bias_analysis.npz')
r=np.load('/work/robust_covariance.npz'); ds=np.load('/work/more_directions.npz')
w5=z['conv5_w'][:,:,0,:]; w6=z['conv6_w'][:,:,:,0]
K=np.einsum('oik,pik->op',w5,w5); L=np.einsum('oik,ojk->ij',w6,w6)
K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
L/=np.sqrt(np.outer(np.diag(L),np.diag(L)))
off=~np.eye(128,dtype=bool)
for dm in ['contrast','raw_raw_raw_raw','pos_raw_pos_raw','pos_raw_pos_pos']:
    d=r['d'] if dm=='contrast' else ds[dm]
    d=d/np.linalg.norm(d,axis=1,keepdims=True)
    print('\nD',dm)
    for m in [.6,.7,.8]:
        residual=a['b']+m*a['s']
        for strength in [.25,.5,1.]:
            # A soft, bounded importance weighting, centered to keep the total scale fixed.
            fac=expit(strength*residual/.7)
            fac/=np.sqrt(np.mean(fac**2))
            Q=K*fac[:,None]*fac[None,:]
            al=np.sum(Q[off]*L[off])/np.sum(L[off]**2)
            E=Q-al*L
            E-=np.eye(128)*np.diag(E).mean()
            sc=np.einsum('jo,op,jp->j',d,E,d)
            print(m,strength,np.round(sc,2),'order',np.argsort(sc)[:6].tolist())
