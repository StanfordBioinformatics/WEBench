# WHY: Derive a kernel-space metric from the source filters and measure 3x3
# projection errors. No input images or network activations are constructed.
import numpy as np
from scipy.linalg import block_diag
W=np.load('/work/source_weights.npz')
bal=np.load('/work/bias_balance.npz')
A=W['conv1_w']
mu=bal['input2']
F=np.fft.fft2(A/np.maximum(mu[:,None,None,None],.12),s=(32,32),axes=(-2,-1))
P=np.einsum('ocxy,odxy->xycd',F.conj(),F)/len(A)
ridge=.025*np.trace(P,axis1=2,axis2=3).real.mean()/3
S=np.linalg.inv(P+ridge*np.eye(3)[None,None])
Cxy=np.fft.ifft2(S,axes=(0,1)).real
coords=[(c,y,x) for c in range(3) for y in range(3) for x in range(5)]
C=np.empty((45,45))
for i,(c,y,x) in enumerate(coords):
    for j,(d,v,u) in enumerate(coords):
        C[i,j]=Cxy[(y-v)%32,(x-u)%32,c,d]
C=(C+C.T)/2
C/=np.trace(C)/45
idx=np.array([i for i,(c,y,x) in enumerate(coords) if x in (1,2,3)])
E=np.eye(45)[idx]
R=C[:,idx]@np.linalg.inv(C[np.ix_(idx,idx)])
Af=A.reshape(32,45)
Ap=Af@R
G=Af@C@Af.T
Gp=Ap@C[np.ix_(idx,idx)]@Ap.T
cos=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
np.fill_diagonal(cos,-1)
print('metric eigenvalues',np.round(np.linalg.eigvalsh(C)[[0,10,20,30,40,44]],4))
print('same-color horizontal metric',np.round(C[5:10,5:10],3))
print('color metric',np.round(C[np.ix_([7,22,37],[7,22,37])],3))
print('nearest row cosine',np.round(np.quantile(cos.max(1),[0,.1,.5,.9,1]),3))
print('per-channel retained kernel energy',np.round(np.diag(Gp)/np.diag(G),3))
print('metric filter norms',np.round(np.sqrt(np.diag(G)),3))
print('full to 3x3 relative projection error',np.sqrt(np.trace(G-Gp)/np.trace(G)))
np.savez('/work/first_metric.npz',C=C,R=R,Csmall=C[np.ix_(idx,idx)],
         projected=Ap.reshape(32,3,3,3),G=G,Gp=Gp)
# Correct the bias-balance design for the fraction of valid spatial offsets.
from scipy.optimize import lsq_linear
centers={}
for l in range(2,7):
    K=W[f'conv{l}_w']
    n={2:32,3:16,4:8,5:8,6:8}[l]
    dil=2 if l==3 else 1
    kh,kw=K.shape[-2:]
    yy=(np.arange(kh)-kh//2)*dil
    xx=(np.arange(kw)-kw//2)*dil
    valid=(1-np.abs(yy)/n)[:,None]*(1-np.abs(xx)/n)[None,:]
    A0=np.einsum('oiyx,yx->oi',K,valid)
    if l==4:
        A0=block_diag(*[A0[g*24:(g+1)*24] for g in range(4)])
    b=W[f'conv{l}_b']; s=A0.sum(1)
    m=-s@b/(s@s)
    ridge=.3*np.linalg.norm(A0,'fro')**2/A0.shape[1]
    u=lsq_linear(np.vstack([A0,np.sqrt(ridge)*np.eye(A0.shape[1])]),
                 np.r_[-b,np.full(A0.shape[1],m*np.sqrt(ridge))],
                 bounds=(m*.3,m*2.0),tol=1e-10).x
    centers[f'm{l-1}']=u
    print('valid-offset bias balance',l,'uniform',round(m,4),
          'vector quantiles',np.round(np.quantile(u,[0,.1,.5,.9,1]),3),
          'relative residual',round(np.linalg.norm(A0@u+b)/np.linalg.norm(b),4))
np.savez('/work/channel_gauges.npz',**centers)
