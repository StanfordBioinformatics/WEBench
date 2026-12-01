# WHY: Compare clean and camera-composed first-layer weight spectra in radial bands.
import sys
sys.path.insert(0,'/work')
from spat import *
from prior import rad2
mu,S,bl,m=setup(W)
o,info=design(W)
N=S.shape[-1]
A=W['cam_gain'][0]*W['cam_mix']
H=np.cos(2*np.pi*np.fft.fftfreq(N)[:,None]*np.arange(-5,6))@W['cam_blur']
H=H[:,None]*H
def pw(k):
    return np.einsum('icxy,cdxy,idxy->ixy',k,S,k.conj(),optimize=True).real
ps=pw(embed_ft(W['conv1_w'],N))
pt=pw(embed_ft(np.einsum('nchw,ck->nkhw',info['lin'],A),N)*H)
f=np.sqrt(rad2)
bands=[(f<=.035),((f>.035)&(f<=.10)),((f>.10)&(f<=.18)),((f>.18)&(f<=.27)),(f>.27)]
a=np.array([ps[:,sel].sum(1)/N**2 for sel in bands]).T
t=np.array([pt[:,sel].sum(1)/N**2 for sel in bands]).T
for i in [0,1,2,4,5,7,8,9,11,13,15,17,18,20,23,25,31]:
    print(i,'power share',np.round(a[i]/a[i].sum(),2),'amplitude transfer',np.round((t[i]/a[i])**.5,2))
