# WHY: Analyze spectra of first-layer filters and algebraically composed convolution kernels; no image or activation is evaluated.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
K1=np.array(W["conv1_w"]); K2=np.array(W["conv2_w"])
M={i:np.array(W[f"conv{i}_w"]).sum((2,3)) for i in range(1,7)}
R4=np.eye(96)
for g in range(4): R4[g*24:(g+1)*24,g*24:(g+1)*24]+=M[4][g*24:(g+1)*24]
C=np.array(W["fc2_w"]); C-=C.mean(0)
P2=C@W["fc1_w"]@M[6]@M[5]@R4@M[3]
P1=P2@M[2]
E2=np.zeros((64,3,11,9))
for y in range(5):
    for x in range(3):
        E2[:,:,2*y:2*y+3,2*x:2*x+5]+=np.einsum("oi,icab->ocab",K2[:,:,y,x],K1)
def descriptors(K):
    N=64
    sp=np.fft.fft2(K,s=(N,N),axes=(-2,-1))
    lum=sp.sum(1)/np.sqrt(3)
    lum_pow=abs(lum)**2
    allpow=(abs(sp)**2).sum(1)
    f=np.fft.fftfreq(N); r=np.sqrt(f[:,None]**2+f[None,:]**2)
    bands=np.stack([lum_pow[:,(r>=lo)&(r<hi)].mean(1) for lo,hi in [(0,.06),(.06,.15),(.15,.3),(.3,.45),(.45,.72)]],axis=1)
    colorDC=K.sum((2,3))
    dc2=np.stack([colorDC.sum(1)**2/3,(colorDC[:,0]-colorDC[:,2])**2/2,
                  (colorDC[:,0]-2*colorDC[:,1]+colorDC[:,2])**2/6],axis=1)
    return np.c_[bands,dc2]
for label,K,P in [("first",K1,P1),("composed second",E2,P2)]:
    D=descriptors(K)
    # Remove per-layer scale, retaining the signed class-to-filter relation.
    P=P/np.linalg.norm(P,axis=1,keepdims=True)
    D=D/(np.linalg.norm(D,axis=0,keepdims=True)+1e-12)
    print(label,"columns: luminance frequency bands; DC luminance, red-blue, magenta-green")
    print(P@D)
    print("within-cat differences [0-6,9-6,0-9]")
    print(np.array([P[0]-P[6],P[9]-P[6],P[0]-P[9]])@D)
    print("white difference 2-3",(P[2]-P[3])@D)
np.savez("/work/kernel_descriptors.npz", K2_composed=E2, P2=P2, P1=P1)
