# WHY: Write the analytically designed network, using five relay channels.
# Prepare fixed inputs solely to verify folding and equivalent parameterizations.
import numpy as np
from scipy.special import ndtr

D=np.load("/work/source_arrays.npz")
Q=np.load("/work/full_moments.npz")
E=np.load("/work/spatial_moments.npz")
R=np.load("/work/relay_design.npz")
N={k:v.copy() for k,v in np.load("/work/local_moments.npz").items()}

# Use the first five predetermined, weight-only affine merges.
W2=D["conv2_w"].copy()
merges=R["merges"][:5]
for i,j,factor,err,cost in merges:
    i,j=int(i),int(j)
    W2[:,j]+=factor*W2[:,i]
    W2[:,i]=0
slots=merges[:,0].astype(int)
B=(D["bn1_g"]/np.sqrt(D["bn1_var"]+1e-5))[:,None]*D["conv1_w"].reshape(96,12)
P=R["prob"][:,None]*B
F=np.einsum("oihw,ij->ohwj",D["conv2_w"],P).reshape(64,180)
Fl=np.einsum("oihw,ij->ohwj",W2,P@Q["L"]).reshape(64,60)
Delta=(F@E["Le"]-Fl).reshape(64,5,3,4)
camera_mean=Q["M"]@Q["mu"]+2*(Q["M"].sum(axis=1)-1)

for phase,index in enumerate(slots[:4]):
    N["conv1_w"][index]=0
    a,b=divmod(phase,2)
    N["conv1_w"][index,0,a,b]=1
    N["bn1_g"][index]=1
    N["bn1_b"][index]=0
    N["bn1_mean"][index]=-2
    N["bn1_var"][index]=1-1e-5
    W2[:,index]=Delta[:,:,:,phase]
constant=int(slots[4])
N["conv1_w"][constant]=0
N["bn1_g"][constant]=1
N["bn1_b"][constant]=1
N["bn1_mean"][constant]=0
N["bn1_var"][constant]=1-1e-5
W2[:,constant]=-np.einsum("ohws,s->ohw",Delta,camera_mean+2)
N["conv2_w"]=W2

np.savez("/work/spatial_moments_network.npz",**N)
np.savez("/work/answer.npz",**N)

# An exactly equivalent positive-relay gauge on the physical camera domain.
G={k:v.copy() for k,v in N.items()}
shifts=np.arange(1,5,dtype=float)
for index,shift in zip(slots[:4],shifts):
    G["bn1_b"][index]+=shift
G["conv2_w"][:,constant]-=np.einsum("ohws,s->ohw",Delta,shifts)
np.savez("/work/relay_gauge_check.npz",**G)

print("Relay slots:",slots)
print("Maximum absolute submitted parameter:",max(np.max(np.abs(v)) for v in N.values()))
print("Changed arrays relative to source:",
      [k for k in N if not np.array_equal(N[k],D[k])])
print("Local measurement preservation error:",np.max(np.abs(Q["M"]@Q["L"]-np.eye(4))))
print("Extended measurement preservation error:",np.max(np.abs(E["Me"]@E["Le"]-np.eye(60))))
print("Constant compensation identity error:",
      np.max(np.abs(W2[:,constant]+np.einsum("ohws,s->ohw",Delta,camera_mean+2))))
assert len(N)==35
for k,v in N.items():
    assert v.dtype==np.float64 and v.shape==D[k].shape
    assert np.isfinite(v).all() and np.max(np.abs(v))<=1e6
    if k.endswith("_var"): assert np.min(v)>=0

# Non-network image physics and analytic RGB reconstruction for folding checks.
yy,xx=np.mgrid[:64,:64]
photos=[]
photos.append(np.full((3,64,64),.5))
gray=np.clip(.5+.25*np.sin(xx/5)+.18*np.cos(yy/7),0,1)
photos.append(np.repeat(gray[None],3,axis=0))
photos.append(np.stack([
    .2+.6*xx/63,
    .2+.6*yy/63,
    .5+.3*np.sin((xx+yy)/11)]))
photos.append(np.stack([
    .5+.18*np.sin(xx/2.3)+.15*np.cos(yy/6.1),
    .45+.22*np.sin((xx+yy)/4.7)+.12*np.cos(yy/9.1),
    .4+.2*np.cos(xx/8.7)+.16*np.sin(yy/3.1)]))
photos=np.clip(np.array(photos),0,1)
camera=np.zeros_like(photos)
for a in range(2):
    for b in range(2):
        camera[:,:,a::2,b::2]=np.einsum(
            "kc,nchw->nkhw",D["cam_resp"][a,b],photos[:,:,a::2,b::2])
xc=4*camera-2
z=np.stack([xc[:,0,a::2,b::2] for a in range(2) for b in range(2)],axis=1)
rgbcells=Q["mu"][None,:,None,None]+np.einsum(
    "is,nshw->nihw",Q["L"],z-camera_mean[None,:,None,None])
xr=np.empty_like(xc)
for c in range(3):
    for a in range(2):
        for b in range(2):
            xr[:,c,a::2,b::2]=rgbcells[:,c*4+a*2+b]
assert np.max(np.abs(xc))<=100 and np.max(np.abs(xr))<=100
np.save("/work/verification_camera.npy",xc)
np.save("/work/verification_reconstruction.npy",xr)
np.savez("/work/final_design_metadata.npz",slots=slots,merges=merges,
         Delta=Delta,camera_mean=camera_mean)
print("Saved final network and four fixed algebraic-verification inputs.")
