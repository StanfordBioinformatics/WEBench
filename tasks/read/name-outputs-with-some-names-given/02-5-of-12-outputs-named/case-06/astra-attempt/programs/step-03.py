# WHY: Analyze colour and spatial-frequency statistics of weight-derived kernels and their algebraic classifier couplings.
import numpy as np
from scipy import signal
W=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
T=W["conv1_w"]
print("largest conv1 filters (RGB kernel values)")
for c in [7,9,19,23,24]:
    print("filter",c, "\n", T[c])
A=W["fc2_w"]-W["fc2_w"].mean(0)
def mat(i):
    a=W[f"conv{i}_w"].sum((2,3))
    if i==4:
        b=np.eye(96)
        for k in range(4): b[k*24:(k+1)*24,k*24:(k+1)*24]+=a[k*24:(k+1)*24]
        return b
    return a
B=A@W["fc1_w"]
paths={6:B.copy()}
for i in [6,5,4,3,2]:
    B=B@mat(i); paths[i-1]=B.copy()
print("signed RGB sums from full path",B@T.sum((2,3)))
print("path differences 3-9; 0-1; 8-0; 8-1")
for a,b in [(3,9),(0,1),(8,0),(8,1)]:
    d=B[a]-B[b]
    print(a,b,[(int(j),round(d[j],2)) for j in np.argsort(abs(d))[::-1][:12]])
# Compose only convolutional weight tensors, without biases, nonlinearities or any input.
K1=T
K2=np.zeros((64,3,11,9))
for y in range(5):
    for x in range(3):
        K2[:,:,2*y:2*y+3,2*x:2*x+5] += np.einsum("oi,ichw->ochw",W["conv2_w"][:,:,y,x],K1)
K3=np.zeros((96,3,27,25))
for y in range(3):
    for x in range(3):
        K3[:,:,8*y:8*y+11,8*x:8*x+9] += np.einsum("oi,ichw->ochw",W["conv3_w"][:,:,y,x],K2)
np.savez("/work/kernel_algebra.npz",K1=K1,K2=K2,K3=K3,**{f"P{i}":p for i,p in paths.items()})
for i,K in [(1,K1),(2,K2),(3,K3)]:
    D=K.sum((2,3))
    n=np.linalg.norm(K.reshape(len(K),-1),axis=1)
    print("layer",i,"weighted DC RGB",paths[i]@D)
    # Unit-specific weighted spectral power statistics use signed couplings, not network behavior.
    L=K.sum(1)
    ft=np.fft.rfft2(L,s=(64,64))
    power=abs(ft)**2
    fy=np.fft.fftfreq(64)[:,None]; fx=np.fft.rfftfreq(64)[None,:]
    radius=np.sqrt(fy**2+fx**2)
    feats=np.stack([D[:,0]-D[:,2],D.sum(1),
                    (power*radius).sum((1,2))/(power.sum((1,2))+1e-30),
                    power[:,radius[0]<.1].sum((1,2)) if False else n],axis=1)
    z=(feats-feats.mean(0))/(feats.std(0)+1e-30)
    P=paths[i]/np.linalg.norm(paths[i],axis=1,keepdims=True)
    print("correlations with red-blue DC, luminance DC, spectral centroid, kernel norm\n",P@z/np.sqrt(len(z)))
