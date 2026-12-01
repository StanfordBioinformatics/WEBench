# WHY: Decompose second-layer kernels into RGB filter patches and measure their
# spectral structure, then summarize them using weight-derived class coefficients.
import numpy as np,sys
from scipy.ndimage import gaussian_filter
sys.path.insert(0,"/work")
from weight_templates import transpose_kernels,inverse_kernel
K=np.maximum(W["conv2_w"],0)
# One dictionary element per second-layer output channel.
P=transpose_kernels(K,W["conv1_w"],(11,9),stride=(2,2))
# A regularized dictionary inverse provides a complementary patch representation.
Q=np.zeros((64,32,8,8))
Q[:,:,:5,:3]=K
I=inverse_kernel(Q,W["conv1_w"],(16,16),stride=(2,2),padding=(1,2),ridge=.1)
H=np.load("/work/full_templates.npz")["h2"].mean((2,3))
H/=H.sum(1,keepdims=True)
C=H-H.mean(0)
print("Most class-associated conv2 filters:")
for u in range(12):
    inds=np.argsort(C[u])[-5:][::-1]
    print(u,[(int(c),round(float(C[u,c]),4)) for c in inds])
# Filter-only low-frequency descriptors.
L=np.mean(I,axis=1)
A=np.fft.fft2(L,axes=(-2,-1))
powr=np.abs(A)**2
yy,xx=np.meshgrid(np.fft.fftfreq(16),np.fft.fftfreq(16),indexing="ij")
rad=xx*xx+yy*yy
bands=np.stack([powr[:,rad<=.025].sum(1),powr[:,(rad>.025)&(rad<.15)].sum(1),
                powr[:,rad>=.15].sum(1)],1)
bands/=bands.sum(1,keepdims=True)
col=I.mean((2,3))
desc=np.c_[bands,col]
D=H@desc
D=(D-D.mean(0))/(D.std(0)+1e-12)
print("Class filter descriptors: [low/mid/high frequency, R,G,B]\n",np.round(D,3))
np.savez("/work/conv2_dictionaries.npz",P=P,I=I,coeff=H,desc=desc)
# Display only the strongest two distinctive patches for three texture-heavy units.
chars=" .:-=+*#%@"
for u in [5,6,7,4]:
    for c in np.argsort(C[u])[-2:][::-1]:
        T=gaussian_filter(L[c],.7)
        T=(T-T.min())/(T.max()-T.min()+1e-12)
        print("Unit",u,"filter",c,"RGB",np.round(col[c],4))
        for row in T: print("".join(chars[min(9,int(x*10))] for x in row))
