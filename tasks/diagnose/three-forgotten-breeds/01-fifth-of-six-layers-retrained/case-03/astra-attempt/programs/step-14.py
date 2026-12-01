# WHY: Fit only weight-Gram matrices to one another and inspect class-directed residuals; no behavioral data are used.
import numpy as np
from scipy.fft import dct
z=np.load('/work/weights.npz'); ds=np.load('/work/more_directions.npz')
a=np.load('/work/bias_analysis.npz')
w5=z['conv5_w'][:,:,0,:]; w6=z['conv6_w'][:,:,:,0]
v5=a['V']; v6=a['C']
for mode in ['full','dc','centered_dc','high']:
    if mode=='full':
        K=np.einsum('oik,pik->op',w5,w5)
        L=np.einsum('oik,ojk->ij',w6,w6)
    elif mode=='dc':
        K=v5@v5.T; L=v6.T@v6
    elif mode=='centered_dc':
        v=v5-v5.mean(1,keepdims=True)
        c=v6-v6.mean(1,keepdims=True)
        K=v@v.T; L=c.T@c
    else:
        f=dct(w5,axis=2,norm='ortho')[:,:,1:]
        g=dct(w6,axis=2,norm='ortho')[:,:,1:]
        K=np.einsum('oik,pik->op',f,f)
        L=np.einsum('oik,ojk->ij',g,g)
    for norm in [False,True]:
        if norm:
            Q=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
            R=L/np.sqrt(np.outer(np.diag(L),np.diag(L)))
        else: Q=K; R=L
        off=~np.eye(128,dtype=bool)
        alpha=np.sum(Q[off]*R[off])/np.sum(R[off]**2)
        E=Q-alpha*R
        E-=np.eye(128)*np.mean(np.diag(E))
        print('\n',mode,'normalize',norm,'offdiagcorr',round(np.corrcoef(Q[off],R[off])[0,1],3),'alpha',round(alpha,3))
        for dm in ['raw_raw_raw_raw','pos_raw_pos_raw','raw_raw_raw_pos','pos_raw_pos_pos']:
            d=ds[dm].copy()
            d/=np.linalg.norm(d,axis=1,keepdims=True)
            score=np.einsum('jo,op,jp->j',d,E,d)
            print(dm,np.round(score,3),'order',np.argsort(score)[:7].tolist())
            # Rank-one coefficient fit between weight matrices, regularized for correlated class directions.
            M=np.einsum('jo,jp->jop',d,d).reshape(16,-1).T
            M-=np.eye(128).reshape(-1,1)/128
            c=np.linalg.solve(M.T@M+.3*np.eye(16),M.T@E.reshape(-1))
            print('  rankone coef',np.round(c,3),'order',np.argsort(c)[:7].tolist())
