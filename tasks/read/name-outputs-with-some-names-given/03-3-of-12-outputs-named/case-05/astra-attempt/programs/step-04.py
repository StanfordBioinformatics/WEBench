# WHY: Compare class weight-path directions with algebraic color/texture descriptors of conv1 filters.
import numpy as np
from scipy.special import expit, ndtr
W=dict(np.load("/work/weights_copy.npz"))
D=dict(np.load("/work/descriptors1.npz"))
np.set_printoptions(precision=3,suppress=True,linewidth=200)
C=W["conv1_w"]; G=C.sum(1)
dc=C.sum((2,3))
gx=np.sum((C[:,:,:,1:]-C[:,:,:,:-1])**2,(1,2,3))**.5
gy=np.sum((C[:,:,1:,:]-C[:,:,:-1,:])**2,(1,2,3))**.5
graypower=np.sum(G**2,(1,2))**.5
chroma=np.sum((C-C.mean(1,keepdims=True))**2,(1,2,3))**.5
high=np.sqrt(np.sum(C*C,(1,2,3))-np.sum(dc*dc,1)/15)
feat=np.c_[dc.sum(1),dc[:,0]-dc[:,2],dc[:,1]-(dc[:,0]+dc[:,2])/2,high,graypower,chroma,gx,gy]
feat=(feat-feat.mean(0))/feat.std(0)
print("Descriptors: brightness, warm, green, highpass, gray_energy, chroma_energy, x_frequency, y_frequency")
F=W["fc2_w"]-W["fc2_w"].mean(0)
desc={}
for mode in ["linear","bias_scaled","svd8","svd16","back_positive","back_contrast","bias_back_contrast"]:
    A=F.copy()
    for name,M in [('fc1',W["fc1_w"])]+[(f'conv{i}',D[f'K{i}']) for i in [6,5,4,3,2]]:
        if mode.startswith('bias'):
            raw=W[name+"_w"]
            norm=np.linalg.norm(raw.reshape(raw.shape[0],-1),axis=1)
            # A diagonal rescaling defined solely from each weight row and bias.
            scale=ndtr(W[name+"_b"]/np.maximum(norm,1e-9))
            A=A*scale
        if mode.startswith('svd'):
            k=int(mode[3:])
            u,s,v=np.linalg.svd(M,full_matrices=False)
            M=(u[:,:k]*s[:k])@v[:k]
        A=A@M
        if "contrast" in mode:
            A=A-A.mean(0)
            A=np.maximum(A,0)
            A=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
        elif mode=="back_positive":
            A=np.maximum(A,0)
            A=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
    A=A-A.mean(0)
    A=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
    desc[mode]=A
    print(mode)
    print(A@feat/np.sqrt(32))
print("Grayscale conv1 kernels")
for i in range(32):
    print(i, np.array2string(G[i],precision=2),sep="\n")
np.savez("/work/descriptors2.npz",features=feat,**desc)
