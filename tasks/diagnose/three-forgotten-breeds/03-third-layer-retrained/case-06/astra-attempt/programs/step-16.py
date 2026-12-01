# WHY: Compare weight-space class-direction energies in conv3 with downstream channel covariance.
import numpy as np
D=np.load('/work/weights.npz'); A=np.load('/work/pathmaps.npz')
P=A['maps'][2]
X=D['conv3_w'].reshape(96,-1)
Xhp=(D['conv3_w']-D['conv3_w'].mean((2,3),keepdims=True)).reshape(96,-1)
Xdc=D['conv3_w'].sum((2,3))
V5=D['conv5_w'].transpose(0,2,3,1).reshape(-1,96)
G5=V5.T@V5
G4=np.zeros((96,96))
for g in range(4):
    T=D['conv4_w'][24*g:24*g+24].transpose(0,2,3,1).reshape(-1,24)
    G4[g*24:(g+1)*24,g*24:(g+1)*24]=T.T@T
def normgram(G):
    s=np.sqrt(np.diag(G))
    return G/(s[:,None]*s[None,:]+1e-15)
def q(P,G):
    return np.einsum('ji,ik,jk->j',P,G,P)
print('unit full-energy HP-energy DC-energy full-correlation C5-correlation C4-correlation')
for j in range(16):
    vals=[q(P,X@X.T)[j],q(P,Xhp@Xhp.T)[j],q(P,Xdc@Xdc.T/9)[j],
          q(P,normgram(X@X.T))[j],q(P,normgram(G5))[j],q(P,normgram(G4))[j]]
    print(j,np.round(vals,3))
# Covariance eigenstructure after whitening by the downstream channel metric.
for typ,Z in [('full',X),('HP',Xhp),('DC',Xdc/3)]:
    G=normgram(Z@Z.T)
    print('\n',typ)
    for reg in [.25,1,4]:
        H=normgram(G5)+reg*np.eye(96)
        ev,U=np.linalg.eigh(H)
        B=(U/np.sqrt(ev))@U.T
        E,V=np.linalg.eigh(B@G@B)
        inds=np.argsort(E)[::-1]
        R=(P@np.linalg.inv(B))
        R/=np.linalg.norm(R,axis=1,keepdims=True)
        scores=np.sum((R@V[:,inds[:3]])**2,axis=1)
        print('reg',reg,'top evals',np.round(E[inds[:5]],2))
        print('scores',np.round(scores,3),'rank',np.argsort(-scores))
