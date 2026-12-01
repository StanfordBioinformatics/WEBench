# WHY: Compare incoming/outgoing weight Gram matrices at conv5 and class-conditioned alignment, without inputs.
import numpy as np
z=np.load('/work/weights.npz'); ds=np.load('/work/directions3.npz')
B=z['conv5_w'][:,:,0,:]; C=z['conv6_w'][:,:,:,0]
occ=np.array([5,6,7,8,7,6,5])/8
pairs={}
for mode in ['full','dc','pad','contrast']:
    if mode=='full':
        BB=B.reshape(128,-1); CC=C.transpose(1,0,2).reshape(128,-1)
    elif mode=='dc':
        BB=B.sum(2); CC=C.sum(2).T
    elif mode=='pad':
        BB=(B*occ).sum(2); CC=(C*occ).sum(2).T
    else:
        BB=(B-B.mean(2,keepdims=True)).reshape(128,-1)
        CC=(C-C.mean(2,keepdims=True)).transpose(1,0,2).reshape(128,-1)
    KB=BB@BB.T; KC=CC@CC.T
    print('\nmode',mode,'Gram cosine',np.sum(KB*KC)/np.linalg.norm(KB)/np.linalg.norm(KC))
    for normalized in [False,True]:
        if normalized:
            KB=KB/np.sqrt(np.diag(KB)[:,None]*np.diag(KB)[None,:])
            KC=KC/np.sqrt(np.diag(KC)[:,None]*np.diag(KC)[None,:])
        kb=KB/np.trace(KB)*128; kc=KC/np.trace(KC)*128
        for direction in ['linear','positivehead','signedhead_posfeat']:
            G=ds[direction]; G/=np.linalg.norm(G,axis=1,keepdims=True)
            eb=np.einsum('ji,ik,jk->j',G,kb,G); ec=np.einsum('ji,ik,jk->j',G,kc,G)
            ratio=eb/ec
            print('norm',normalized,direction,'ratio',np.round(ratio,3),'lowest',np.argsort(ratio)[:6].tolist())
        if not normalized:
            ev,U=np.linalg.eigh(kc+.1*np.eye(128))
            inv= (U/np.sqrt(ev))@U.T
            residual=inv@kb@inv
            eg,V=np.linalg.eigh(residual)
            print('generalized eigenvalues',np.round(eg[:10],3),np.round(eg[-5:],3))
# Channelwise norm balance as an independent statistic.
nB=np.linalg.norm(B.reshape(128,-1),axis=1)
nC=np.linalg.norm(C.transpose(1,0,2).reshape(128,-1),axis=1)
print('\nchannel norm correlation',np.corrcoef(nB,nC)[0,1])
for key in ['linear','positivehead','signedhead_posfeat']:
    G=ds[key]; Q=np.maximum(G,0); Q/=Q.sum(1,keepdims=True)
    for measure in [nB,nB/nC,np.log(nB/nC)]:
        s=Q@measure
        print(key,'scores',np.round(s,4),'lowest',np.argsort(s)[:6].tolist())
