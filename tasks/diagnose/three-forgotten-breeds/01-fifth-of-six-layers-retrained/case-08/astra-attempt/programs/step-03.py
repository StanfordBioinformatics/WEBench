# WHY: Decompose conv5 weight paths by spatial frequency and compare class-directed tensor energies.
import numpy as np
from scipy.fft import dct
z=np.load("/work/weights.npz")
C=z["fc2_w"]-z["fc2_w"].mean(0)
F=z["fc1_w"]; B=z["conv6_w"][:,:,:,0]; A=z["conv5_w"][:,:,0,:]
D6=C@F
variants={
"signed": D6@B.sum(2),
"relu_reverse": np.maximum(np.maximum(C,0)@F,0)@B.sum(2),
"relu_D6": np.maximum(D6,0)@B.sum(2),
"relu_all": np.maximum(np.maximum(np.maximum(C,0)@F,0)@B.sum(2),0)
}
FA=dct(A,axis=2,norm="ortho")
for key,D in variants.items():
    D=D/np.linalg.norm(D,axis=1)[:,None]
    P=np.einsum("jo,oik->jik",D,FA)
    en=(P*P).sum(1)
    norm=np.sqrt(en.sum(1))
    base=np.einsum("jo,o->j",D*D,(A*A).sum((1,2)))
    print("\n",key)
    print("j norm, DCenergy/freq1-6, DC+1/2-6, energy/diagonal_baseline, bias")
    for j in range(16):
        print(j,np.round([norm[j],en[j,0]/en[j,1:].mean(),
                            en[j,:2].mean()/en[j,2:].mean(),
                            norm[j]**2/base[j],D[j]@z["conv5_b"]],4))
    print("DCT energies rows by class:")
    print(np.round(en,4))
np.savez("/work/reverse.npz",**variants)
