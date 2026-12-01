# WHY: Measure spatial-frequency structure of weight-composed filters and its alignment with class weight directions.
import numpy as np
from scipy.signal import convolve2d
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"]);A-=A.mean(axis=0,keepdims=True)
B=np.asarray(W["fc1_w"])
def dc(i):
    T=np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3))
    if i==4:
        Q=np.zeros((96,96))
        for g in range(4):Q[24*g:24*g+24,24*g:24*g+24]=T[24*g:24*g+24]
        T=np.eye(96)+Q
    return T
D=A@B
C={}
for i in [6,5,4,3,2,1]:
    C[i]=D.copy()
    if i>1:D=D@dc(i)
F={1:np.asarray(W["conv1_w"]).copy()}
for layer,stride,dilation in [(2,2,1),(3,4,2)]:
    K=np.asarray(W[f"conv{layer}_w"])
    prev=F[layer-1]
    hh=prev.shape[2]+(K.shape[2]-1)*stride*dilation
    ww=prev.shape[3]+(K.shape[3]-1)*stride*dilation
    T=np.zeros((K.shape[0],3,hh,ww))
    for y in range(K.shape[2]):
        for x in range(K.shape[3]):
            val=np.einsum("oi,ichw->ochw",K[:,:,y,x],prev,optimize=True)
            yy=y*stride*dilation;xx=x*stride*dilation
            T[:,:,yy:yy+prev.shape[2],xx:xx+prev.shape[3]]+=val
    F[layer]=T
freq=np.fft.fftfreq(64)
yy,xx=np.meshgrid(freq,freq,indexing="ij")
r=np.hypot(xx,yy)
bands=[r<.045,(r>=.045)&(r<.10),(r>=.10)&(r<.20),(r>=.20)&(r<.35),r>=.35]
angles=[(abs(xx)>2*abs(yy))&(r>.05),
        (abs(yy)>2*abs(xx))&(r>.05)]
for layer in [1,2,3]:
    T=F[layer]
    P=np.abs(np.fft.fft2(T,s=(64,64),axes=(-2,-1)))**2
    P=P.sum(axis=1)
    norm=np.linalg.norm(T.reshape(len(T),-1),axis=1)
    features=np.stack([P[:,mask].mean(axis=1) for mask in bands+angles],axis=1)
    # Energy divided by filter norm is the homogeneous, degree-one spectral descriptor.
    features/=norm[:,None]
    DD=C[layer]/np.linalg.norm(C[layer],axis=1,keepdims=True)
    vals=DD@features
    print("\nLayer",layer,"spectral bands low->high, horizontal/vertical frequencies:\n",vals)
    print("Pair contrasts (first minus second):")
    for i,j in [(0,4),(1,2),(3,7),(5,6)]:
        print((i,j),vals[i]-vals[j])
np.savez("/work/composed_filter_weights.npz",**{f"layer{i}":F[i] for i in F})
