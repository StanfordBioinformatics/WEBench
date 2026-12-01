# WHY: Measure orientation and frequency structure of learned kernels and their weight-path associations, independently of any image.
import numpy as np
W=np.load("/work/weights_copy.npz")
K=W["conv1_w"]
lum=K.sum(1)
print("Achromatic first-layer kernels, normalized individually:")
for i in range(32):
    print(i,np.round(lum[i]/max(np.abs(lum[i]).max(),1e-12),2).tolist())
# Build effective conv2-over-conv1 linear kernels by multiplying weight tensors.
E=np.zeros((64,3,11,9))
for y in range(5):
    for x in range(3):
        E[:,:,2*y:2*y+3,2*x:2*x+5]+=np.einsum("oi,ichw->ochw",W["conv2_w"][:,:,y,x],K,optimize=True)
np.save("/work/effective_conv2_kernels.npy",E)
def descriptors(K):
    n=K.shape[0]
    L=K.sum(1)
    P=np.abs(np.fft.fft2(L,s=(64,64)))**2
    fy=np.fft.fftfreq(64)[:,None];fx=np.fft.fftfreq(64)[None,:]
    r=np.sqrt(fy*fy+fx*fx)
    total=P.sum((1,2))
    dc=K.sum((2,3))
    dn=np.linalg.norm(K.reshape(n,-1),axis=1)
    return np.column_stack([
        dn,
        (P*r).sum((1,2))/total,
        (P*(np.abs(fx)>np.abs(fy))).sum((1,2))/total,
        (P*(r<.15)).sum((1,2))/total,
        dc.sum(1),dc[:,0]-dc[:,2],
        np.linalg.norm((K-K.mean(1,keepdims=True)).reshape(n,-1),axis=1)/dn
    ])
d1=descriptors(K);d2=descriptors(E)
def path_to(layer,mode):
    A=W["fc2_w"]-W["fc2_w"].mean(0)
    A=A@W["fc1_w"]
    for l in range(6,layer,-1):
        k=W[f"conv{l}_w"]
        if l==4:
            m=np.zeros((96,96))
            for g in range(4):m[g*24:(g+1)*24,g*24:(g+1)*24]=k[g*24:(g+1)*24].sum((2,3))
            m+=np.eye(96)
        else:m=k.sum((2,3))
        if mode=="normalized":m/=np.maximum(np.linalg.norm(m,axis=1,keepdims=True),1e-12)
        if mode=="centered":m-=m.mean(0)
        A=A@m
    return A
print("Columns: kernel norm, mean frequency, horizontal frequency fraction, low frequency fraction, luminance DC, red-blue DC, color fraction")
for layer,D in [(1,d1),(2,d2)]:
    for mode in ["raw","normalized","centered"]:
        A=path_to(layer,mode)
        # Center each descriptor across filters to remove the common path mass.
        R=A@(D-D.mean(0))
        R=(R-R.mean(0))/np.maximum(R.std(0),1e-12)
        print("layer",layer,mode,"\n",np.round(R,2))
