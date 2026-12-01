# WHY: Compare Fourier symbols of source and compensated convolution weights; this does not run either network.
import numpy as np
d=np.load("/work/source_weights.npz")
a=np.load("/work/direct_inverse.npz")
k=d["conv1_w"]; kn=a["conv1_w"]
coords=np.stack(np.meshgrid(np.arange(-1,2),np.arange(-2,3),indexing="ij"),-1).reshape(-1,2)
S=.2*np.eye(3)+.8*np.ones((3,3))
t=np.arange(-5,6); b=d["cam_blur"]
print("direction, frequency, coherent gain, effective/source norm, normalized coefficient error")
for direction in [(1,0),(0,1),(2**-.5,2**-.5)]:
    for f in [0,.025,.05,.075,.1,.15,.2,.25,.3]:
        omega=2*np.pi*f*np.array(direction)
        e=np.exp(-1j*(coords@omega))
        src=k.reshape(32,3,15)@e
        cam=(np.cos(omega[0]*t)@b)*(np.cos(omega[1]*t)@b)
        eff=(kn.reshape(32,3,15)@e)*cam
        norm0=np.einsum("oc,cd,od->",src.conj(),S,src).real
        norm1=np.einsum("oc,cd,od->",eff.conj(),S,eff).real
        cross=np.einsum("oc,cd,od->",src.conj(),S,eff)
        print(direction, f, np.round([cross.real/norm0,np.sqrt(norm1/norm0),
                         np.sqrt(max(norm0+norm1-2*cross.real,0)/norm0)],3))
