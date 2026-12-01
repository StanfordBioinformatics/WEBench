# WHY: Describe learned first-layer filters and pairwise reverse-weight contrasts; this is tensor analysis only.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=180)
F=np.asarray(W["conv1_w"])
dirs=np.load("/work/reverse_directions.npz")
for i in [0,3,8,9,10,19,21,22,23,25,28,31]:
    print("\nFilter",i,"luminance weights:\n",F[i].sum(axis=0))
    print("horizontal/vertical neighbor products:",
          np.sum(F[i,:,:,1:]*F[i,:,:,:-1])/np.sum(F[i]**2),
          np.sum(F[i,:,1:,:]*F[i,:,:-1,:])/np.sum(F[i]**2))
# Spectral descriptors of the filters themselves.
fft=np.fft.fft2(F,s=(32,32),axes=(-2,-1))
power=np.sum(abs(fft)**2,axis=1)
freq=np.fft.fftfreq(32)
r=np.sqrt(freq[:,None]**2+freq[None,:]**2)
desc=np.stack([power[:,r<.12].mean(axis=1),
               power[:,(r>=.12)&(r<.28)].mean(axis=1),
               power[:,r>=.28].mean(axis=1)],axis=1)
desc=desc/desc.sum(axis=1,keepdims=True)
dc=F.sum(axis=(2,3))
descriptors=np.column_stack([dc,dc.sum(axis=1),np.linalg.norm(dc,axis=1),desc])
print("\nDescriptors: R,G,B,brightness,DC magnitude,low/mid/high frequency")
for mode in ["signed","normalized_signed"]:
    D=dirs[mode]
    D=D/np.linalg.norm(D,axis=1,keepdims=True)
    print(mode,"\n",D@descriptors)
    for i,j in [(0,4),(1,2),(3,7),(5,6)]:
        d=D[i]-D[j]
        ids=np.argsort(abs(d))[-10:][::-1]
        print((i,j),"contrasting filter weights",[(int(k),round(d[k],3)) for k in ids])
