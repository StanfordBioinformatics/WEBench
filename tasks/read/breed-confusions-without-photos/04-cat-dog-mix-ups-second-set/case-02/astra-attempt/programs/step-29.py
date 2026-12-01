# WHY: Compose early convolution kernels and inspect their frequency-energy signatures against head directions.
import numpy as np
w=np.load("/work/weights_copy.npz")
K1=w["conv1_w"]
K2=np.zeros((64,3,11,9))
for a in range(5):
    for b in range(3):
        K2[:,:,2*a:2*a+3,2*b:2*b+5]+=np.einsum("oi,ichw->ochw",w["conv2_w"][:,:,a,b],K1,optimize=True)
K3=np.zeros((96,3,27,25))
for a in range(3):
    for b in range(3):
        K3[:,:,8*a:8*a+11,8*b:8*b+9]+=np.einsum("oi,ichw->ochw",w["conv3_w"][:,:,a,b],K2,optimize=True)
A=(w["fc2_w"]-w["fc2_w"].mean(0))@w["fc1_w"]
for l in [6,5]: A=A@w[f"conv{l}_w"].sum((2,3))
K4=np.zeros((96,96))
for gr in range(4): K4[24*gr:24*(gr+1),24*gr:24*(gr+1)]=w["conv4_w"][24*gr:24*(gr+1)].sum((2,3))
A=A@(np.eye(96)+.5*K4)
axes={"gray":np.array([1,1,1])/np.sqrt(3),
      "red-blue":np.array([1,0,-1])/np.sqrt(2),
      "green-magenta":np.array([-1,2,-1])/np.sqrt(6)}
for layer,K,D in [(3,K3,A),(2,K2,A@w["conv3_w"].sum((2,3)))]:
    print("\nComposed layer",layer)
    for name,v in axes.items():
        T=np.einsum("ochw,c->ohw",K,v)
        F=np.fft.fft2(T,s=(64,64))
        fy=np.fft.fftfreq(64)[:,None];fx=np.fft.fftfreq(64)[None,:]
        freq=np.sqrt(fx*fx+fy*fy)
        for lo,hi in [(0,.06),(.06,.13),(.13,.25),(.25,.4),(.4,.72)]:
            mask=(freq>=lo)&(freq<hi)
            E=np.sqrt((np.abs(F[:,mask])**2).mean(1))
            z=D@E
            z/=np.linalg.norm(z)
            print(name,lo,hi,np.round(z,2))
        z=D@T.sum((1,2))
        z/=np.linalg.norm(z)
        print(name,"signed DC",np.round(z,2))
