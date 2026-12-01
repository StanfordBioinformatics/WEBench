# WHY: Measure structural class-path gains through conv1 and conv2 by composing their kernels.
import numpy as np
z=np.load("/work/weights.npz"); p=np.load("/work/path_analysis.npz")
A=z["conv2_w"]
B=z["conv1_w"]
C=np.zeros((64,3,11,9))
for a in range(5):
    for b in range(3):
        C[:,:,2*a:2*a+3,2*b:2*b+5]+=np.einsum("oi,icxy->ocxy",A[:,:,a,b],B)
# Spectral energy summaries of the composed weight tensors.
H=np.fft.rfft2(C,s=(32,32),axes=(-2,-1))
fy=np.fft.fftfreq(32)[:,None];fx=np.fft.rfftfreq(32)[None,:]
freq=np.sqrt(fy*fy+fx*fx)
specs=[np.ones_like(freq),1/np.maximum(freq,1/32),1/np.maximum(freq,1/32)**2]
print("j: gain conv2->composed conv1/2, for white, 1/f, 1/f^2 spectral weightings")
for mode in ["linear","centered","support","support_norm"]:
    D=p[mode].copy()
    if mode.startswith("support"):D-=D.mean(0)
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    direct=D@A.reshape(64,-1)
    composed=np.einsum("jo,ocxy->jcxy",D,H)
    print("MODE",mode)
    for j in range(16):
        v=[]
        for sp in specs:
            denom=np.mean(np.sum(np.abs(H)**2*sp[None,None,:,:],axis=(1,2,3)))
            v.append(np.sqrt(np.sum(np.abs(composed[j])**2*sp)/denom))
        col=np.linalg.norm(D[j]@C.sum((2,3)),axis=0)
        print(j,np.round(v,3),"DC",round(float(col),3))
# Per-class head statistics independent of conv2.
F=z["fc2_w"]-z["fc2_w"].mean(0)
print("Head DC composed norms:",np.round(np.linalg.norm(F@z["fc1_w"],axis=1),3))
np.savez("/work/composed_weights.npz",C=C)
