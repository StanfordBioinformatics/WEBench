# WHY: Look for exact initialization-lattice signatures and inspect temporal frequency content of incoming rows.
import numpy as np
from scipy.fft import dct
D=np.load("/work/source.npz")
C=D["W3"]; E=D["W4"]; B=D["W2"]; A=D["W1"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for axis in [0,1]:
    out=np.mean(np.abs(C)>.0625,axis=axis)
    lattice=np.mean(C*2**27==np.round(C*2**27),axis=axis)
    norm=np.linalg.norm(C,axis=axis)
    ix=np.argsort(out)[:30]
    print("W3 axis",axis,"index,outside,lattice,norm\n",np.c_[ix,out[ix],lattice[ix],norm[ix]])
out=np.mean(np.abs(E)>.0625,axis=0)
lat=np.mean(E*2**27==np.round(E*2**27),axis=0)
ix=np.argsort(out)[:20]
print("W4",np.c_[ix,out[ix],lat[ix]])
F=dct(A.reshape(12,2,48),axis=-1,norm="ortho")
print("W1 DCT first 6 each modality\n",F[:,:,:6].reshape(12,12))
print("W1 high frequency RMS",np.sqrt(np.mean(F[:,:,16:]**2,axis=(1,2))))
np.save("/work/W1_dct.npy",F)
