# WHY: Check conv4 suppression with upstream weight-Gram metrics and Fourier-domain kernel products, without network execution.
import numpy as np
w=np.load('/work/weights.npz'); z=np.load('/work/contractions.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
D=z['signed']; D/=np.linalg.norm(D,axis=1,keepdims=True); M=z['M']
def sc(S):
    return np.einsum('ij,jk,kl,il->i',D,M,S,D)/np.einsum('ij,jk,ik->i',D,S,D)
C3=w['conv3_w']
matrices={
 'conv3_flat':C3.reshape(96,-1),
 'conv3_sum':C3.sum((2,3)),
 'conv3_conv2': C3.sum((2,3))@w['conv2_w'].sum((2,3)),
}
for name,B in matrices.items():
    S=B@B.T
    for corr in [False,True]:
        Q=S.copy()
        if corr:
            sd=np.sqrt(np.diag(Q));Q=Q/sd[:,None]/sd[None,:]
        Q=Q/np.trace(Q)*96
        for mix in [0.25,1.]:
            q=(1-mix)*np.eye(96)+mix*Q
            s=sc(q)
            print(name,'corr',corr,'mix',mix,s,'lowest',np.argsort(s)[:5])
# Frequency-space contractions, normalized separately at each frequency.
A=(w['fc2_w']-w['fc2_w'].mean(0))@w['fc1_w']
def fourier(K,fy,fx):
    yy=np.arange(K.shape[2])-(K.shape[2]//2)
    xx=np.arange(K.shape[3])-(K.shape[3]//2)
    e=np.exp(1j*(fy*yy[:,None]+fx*xx[None,:]))
    return np.einsum('oihw,hw->oi',K,e)
for freq in [0,0.2,0.4,0.6,0.8,1.2,1.57]:
    scores=[]
    for theta in np.arange(8)*np.pi/4:
        fy=freq*np.sin(theta);fx=freq*np.cos(theta)
        V=A@fourier(w['conv6_w'],fy,fx)@fourier(w['conv5_w'],fy,fx)
        B=np.zeros((96,96),complex)
        C=fourier(w['conv4_w'],fy,fx)
        for g in range(4):B[24*g:24*(g+1),24*g:24*(g+1)]=C[24*g:24*(g+1)]
        s=np.einsum('ij,jk,ik->i',V,B,V.conj()).real/np.sum(np.abs(V)**2,axis=1)
        scores.append(s)
    s=np.mean(scores,axis=0)
    print('freq',freq,s,'lowest',np.argsort(s)[:6])
