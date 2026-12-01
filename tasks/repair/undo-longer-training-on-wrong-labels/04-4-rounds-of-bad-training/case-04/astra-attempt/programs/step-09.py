# WHY: Measure weight-only alignment of class-centered linear head products with the unchanged trunk.
import numpy as np
Z=np.load('/work/source_weights.npz'); D0=np.load('/work/drift_analysis.npz'); D1=np.load('/work/firstlayer_analysis.npz')
A=Z['fc1_w']; B=Z['fc2_w']; q=D0['q']; shift=D1['shift']
S=np.array([2,5,8,9,10,11]); T=np.array([3,6])
E=Z['mislabel_matrix'].T-np.eye(12)
F=Z['conv6_w'].reshape(128,-1); F/=np.linalg.norm(F,axis=1,keepdims=True)
G=F@F.T; ix=np.triu_indices(128,1)
def measure(Ar,Br):
    Br=Br-Br.mean(0)
    C=Br@Ar
    H=C.T@C
    hc=H[ix]-H[ix].mean();gc=G[ix]-G[ix].mean()
    # Both raw and normalized Gram alignment are tensor relationships.
    Hn=H/np.sqrt(np.maximum(np.diag(H)[:,None]*np.diag(H)[None,:],1e-20))
    An=Ar/np.linalg.norm(Ar,axis=0,keepdims=True)
    return [float(np.corrcoef(G[ix],H[ix])[0,1]),float(np.corrcoef(G[ix],Hn[ix])[0,1]),
            float(np.corrcoef(G[ix],(An.T@An)[ix])[0,1]),float(np.linalg.norm(C))]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("source",measure(A,B))
for rho in [0,.25,.45,.7,1.]:
    sp=np.zeros(12);sp[S]=1;sp[T]=-rho
    for scale in [.75,1.,1.25]:
        Br=B+scale*sp[:,None]*q
        print("output rho/scale",rho,scale,measure(A,Br))
Br=D0['B0'];Bc=Br-Br.mean(0);L=Bc.T@E@Bc
for eta in [0.,.05,.1,.15,.2]:
    for gamma in [0.,.5,1.]:
        Ar=A-eta*L@A-gamma*shift[:,None]
        print("firstlayer eta/gamma",eta,gamma,measure(Ar,Br))
Ar=A-.1*L@A
for tau in [0.,.005,.01,.02,.04,.08]:
    Brr=Br-tau*E@Bc@(A@A.T)
    print("output signal rewind",tau,measure(Ar,Brr),"B rownorms",np.linalg.norm(Brr-Brr.mean(0),axis=1))
