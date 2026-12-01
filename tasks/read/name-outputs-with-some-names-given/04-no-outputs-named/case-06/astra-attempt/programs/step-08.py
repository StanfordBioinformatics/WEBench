# WHY: Decompose early-layer kernels into luminance/chromatic components and summarize their spatial frequency structure.
import numpy as np
from scipy.signal import convolve2d
D=np.load("/work/source_weights.npz")
B=D["conv1_w"]
np.set_printoptions(precision=3,suppress=True,linewidth=170)
basis=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
basis/=np.linalg.norm(basis,axis=1,keepdims=True)
T=np.einsum("kc,icxy->ikxy",basis,B)
print("conv1 columns: DC(lum,warm,magenta), spatial energies(lum,warm,magenta), horizontal/vertical lum variation")
s1=[]
for i in range(32):
    a=T[i]
    dc=a.sum((1,2))
    en=((a-a.mean((1,2),keepdims=True))**2).sum((1,2))
    dx=(np.diff(a[0],axis=1)**2).sum()
    dy=(np.diff(a[0],axis=0)**2).sum()
    s1.append(np.r_[dc,en,dx,dy])
    print(i,np.round(dc,2),np.round(en,2),np.round([dx,dy],2))
s1=np.array(s1)
print("\nHigh-energy first-layer luminance kernels")
for i in (7,9,18,20,23,29,31):
    print(i,"\n",T[i,0])
# Compose second-layer kernels with first-layer kernels, treating ReLU as absent.
C=D["conv2_w"]
Ceff=np.zeros((64,3,11,9))
for o in range(64):
    for i in range(32):
        k=np.zeros((9,5));k[::2,::2]=C[o,i]
        for c in range(3):
            Ceff[o,c]+=convolve2d(k,B[i,c],mode="full")
s2=[]
for a in np.einsum("kc,icxy->ikxy",basis,Ceff):
    dc=a.sum((1,2))
    ac=a-a.mean((1,2),keepdims=True)
    en=(ac*ac).sum((1,2))
    spec=abs(np.fft.fft2(ac[0],s=(32,32)))**2
    fy,fx=np.meshgrid(np.fft.fftfreq(32),np.fft.fftfreq(32),indexing="ij")
    rr=np.sqrt(fx*fx+fy*fy)
    bands=np.array([spec[rr<.15].sum(),spec[(rr>=.15)&(rr<.3)].sum(),spec[rr>=.3].sum()])
    bands/=bands.sum()+1e-12
    dx=(np.diff(a[0],axis=1)**2).sum()
    dy=(np.diff(a[0],axis=0)**2).sum()
    s2.append(np.r_[dc,en,bands,dx,dy])
s2=np.array(s2)
np.savez("/work/early_filter_stats.npz",s1=s1,s2=s2,conv2_effective=Ceff)
# Back-project only as far as the second layer.
F=D["fc2_w"]-D["fc2_w"].mean(0,keepdims=True)
mats=[D["fc1_w"]]
for l in (6,5,4,3):
    m=D[f"conv{l}_w"].sum((2,3))
    if l==4:
        q=np.zeros((96,96))
        for g in range(4):q[g*24:(g+1)*24,g*24:(g+1)*24]=m[g*24:(g+1)*24]
        m=q+np.eye(96)
    mats.append(m)
for power in (.35,1.):
    p=F.copy()
    for m in mats:
        u,s,v=np.linalg.svd(m,full_matrices=False)
        p=p@((u*(s/np.median(s))**power)@v)
        p-=p.mean(0,keepdims=True)
        p/=np.linalg.norm(p,axis=1,keepdims=True)
    z=(s2-s2.mean(0))/s2.std(0)
    print("\nconv2 kernel associations, SVD power",power)
    print("columns: DC L/W/M; AC energy L/W/M; spectral low/mid/high; dx/dy")
    print(np.round(p@z,2))
