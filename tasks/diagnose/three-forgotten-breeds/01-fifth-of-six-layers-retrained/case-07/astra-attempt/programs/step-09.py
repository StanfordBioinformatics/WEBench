# WHY: Measure conditional class-path strength from weight Gram matrices and pseudoinverses.
import numpy as np
from scipy.fft import dct
z=np.load('/work/weights.npz')
A=z['conv5_w'][:,:,0,:]; B=z['conv6_w'][:,:,:,0]
C=z['fc2_w']-z['fc2_w'].mean(0); F=z['fc1_w']
P=np.eye(16)-np.ones((16,16))/16
def invdiag(X, frac=.01):
    X=P@X
    G=X@X.T
    G+=frac*np.trace(G)/15*P+np.ones((16,16))/16
    I=np.linalg.inv(G)-np.ones((16,16))/16
    return np.diag(I)
for neg in [0,.5,1]:
    E=(C*np.where(C>0,1,neg))@F
    E*=np.where(E>0,1,neg)
    E=P@E
    D=E@B.sum(2)
    print("negative path",neg)
    for gate in ['signed','positive']:
        T=D if gate=='signed' else np.maximum(D,0)
        T=P@T
        den=invdiag(T)
        for freq in ['dc','low','all','hf']:
            Q=dct(A,axis=2,norm='ortho')
            if freq=='dc': V=Q[:,:,:1]
            elif freq=='low': V=Q[:,:,:3]
            elif freq=='hf': V=Q[:,:,3:]
            else: V=Q
            K=np.einsum('jo,oik->jik',T,V).reshape(16,-1)
            gain=np.sqrt(den/invdiag(K))
            print(gate,freq,np.round(gain,3),"lowest",np.argsort(gain)[:5])
    # Also conditional gain across the unmodified conv6 for comparison.
    e6=invdiag(E); e5=invdiag(D)
    print("conv6 gain",np.round(np.sqrt(e6/e5),3))
