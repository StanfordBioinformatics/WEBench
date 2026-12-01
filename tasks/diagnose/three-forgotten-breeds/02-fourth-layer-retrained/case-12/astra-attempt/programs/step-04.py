# WHY: Compute several independent tensor-contraction diagnostics without evaluating activations.
import numpy as np
z=np.load('/work/weights.npz'); t=np.load('/work/path_analysis.npz')
M=t['M4']; I=np.eye(96); b=z['conv4_b']; b3=z['conv3_b']
K=z['conv3_w'].reshape(96,-1); G=K@K.T
G/=np.sqrt(np.outer(np.diag(G),np.diag(G)))
for name in ['linear','signed_back','relu_back']:
    raw=t[name]
    for centered in [False,True]:
        P=raw-raw.mean(0) if centered else raw.copy()
        print('\n',name,'centered',centered,
              ': j | signed-pos gain | norm gain | upstream-Gram gain | bias+conv3-bias contraction')
        for j,p in enumerate(P):
            q=np.maximum(p,0); pn=np.linalg.norm(p); qn=np.linalg.norm(q)
            v=p@(I+M)
            gain=p@M@q/(pn*qn+1e-12)
            ng=np.linalg.norm(v)/(pn+1e-12)
            gg=(v@G@v/(p@G@p+1e-12))**.5
            bc=p@(b+M@b3)/(pn+1e-12)
            print(j,*np.round([gain,ng,gg,bc],4))
# Fit only between weight tensors: compare the learned residual to upstream/downstream channel Grams.
D=z['conv5_w'].transpose(1,0,2,3).reshape(96,-1)
H=D@D.T
H/=np.sqrt(np.outer(np.diag(H),np.diag(H)))
mask=np.zeros((96,96),bool)
for g in range(4): mask[24*g:24*g+24,24*g:24*g+24]=True
features=np.stack([np.ones_like(M),I,G,H],axis=-1)
coef=np.linalg.lstsq(features[mask],M[mask],rcond=None)[0]
res=M-np.einsum('ijk,k->ij',features,coef)*mask
print('\nWeight-only Gram regression coefficients',coef)
for name in ['linear','signed_back','relu_back']:
    P=t[name]-t[name].mean(0)
    P/=np.linalg.norm(P,axis=1,keepdims=True)
    print(name,'residual quadratic',np.round(np.einsum('ji,ik,jk->j',P,res,P),4))
np.savez('/work/gram_analysis.npz',G=G,H=H,res=res)
