# WHY: Measure class-weighted filter spectra and color covariance directly from convolution weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
C=np.load('/work/path_summaries.npz')['headgate']
F=np.asarray(W['conv1_w'])
n=64
Z=np.fft.fft2(F,s=(n,n),axes=(-2,-1))
fy=np.fft.fftfreq(n)[:,None]; fx=np.fft.fftfreq(n)[None,:]
rad=np.sqrt(fx*fx+fy*fy)
bins=[0,.08,.16,.24,.34,.45,.58,.72]
lum=np.abs(Z.sum(1))**2
chr=np.sum(np.abs(Z-Z.mean(1,keepdims=True))**2,axis=1)
norm=np.sqrt(np.sum(F*F,axis=(1,2,3)))
for label,P in [('luminance',lum),('chromatic',chr)]:
    Q=np.array([P[:,(rad>=a)&(rad<b)].mean(1) for a,b in zip(bins[:-1],bins[1:])]).T
    for scaling in [0,1,2]:
        R=C@(Q/norm[:,None]**scaling)
        R/=np.linalg.norm(R)
        print(label,'inverse norm power',scaling,'bands',bins,'\n',R)
DC=F.sum((2,3))
for scaling in [0,1,2]:
    print('DC quadratic forms inverse norm power',scaling)
    for u in range(8):
        Q=(DC.T*(C[u]/norm**scaling))@DC
        eig,vec=np.linalg.eigh(Q)
        print(u,'eig',eig,'positive-axis',vec[:,-1],'negative-axis',vec[:,0])
print('per-filter low/mid/high luminance energy fractions')
for c in range(32):
    E=np.array([lum[c,rad<.16].sum(),lum[c,(rad>=.16)&(rad<.34)].sum(),lum[c,rad>=.34].sum()])
    print(c,np.round(E/E.sum(),3))
