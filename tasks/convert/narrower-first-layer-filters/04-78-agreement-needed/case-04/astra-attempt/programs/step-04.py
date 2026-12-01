# WHY: Compare analytic kernel projections using weight-space quadratic forms.
# No images, activations, logits, or behavioral scores are computed.
import numpy as np
d=np.load("/work/source_weights.npz")
m=np.load("/work/metric_diagnostics.npz")
w=d["conv1_w"].reshape(32,3,15)
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
keep=np.flatnonzero(np.abs(pos[:,1])<=1)
N=256
f=2*np.pi*np.fft.fftfreq(N)
yy,xx=np.meshgrid(f,f,indexing="ij")
dd=pos[:,None]-pos[None,:]
def spatial(p,cut=.08,blur=0):
    sp=(xx*xx+yy*yy+cut*cut)**(-p/2)*np.exp(-blur*(xx*xx+yy*yy))
    ac=np.fft.ifft2(sp).real
    ac/=ac[0,0]
    return ac[dd[:,:,0]%N,dd[:,:,1]%N]
mask=[]
for y in range(0,64,2):
    for x in range(0,64,2):
        mask.append(((pos[:,0]+y>=0)&(pos[:,0]+y<64)&
                     (pos[:,1]+x>=0)&(pos[:,1]+x<64)).astype(float))
mask=np.array(mask)
pair=mask.T@mask/len(mask)
meanmask=mask.mean(0)
colour=m["free_colour"]
dc=d["conv1_w"].sum(axis=(2,3))
fit=np.linalg.lstsq(np.column_stack([np.ones(32),-dc]),d["conv1_b"],rcond=None)[0]
mu=fit[1:]
def project(S,padding=False,constrain=True):
    if padding:
        # Covariance of zero-padded patch positions, including mask variation.
        C=np.kron(colour,S*pair)+np.kron(np.outer(mu,mu),pair-np.outer(meanmask,meanmask))
    else:
        C=np.kron(colour,S)
    k=np.concatenate([keep+15*c for c in range(3)])
    K=C[np.ix_(k,k)]
    cross=C[k,:]
    T=np.linalg.solve(K,cross)
    if constrain:
        A=np.kron(np.eye(3),np.ones((1,9)))
        B=np.kron(np.eye(3),np.ones((1,15)))
        KA=np.linalg.solve(K,A.T)
        T += KA@np.linalg.solve(A@KA,B-A@T)
    wn=w.reshape(32,45)@T.T
    embed=np.zeros((32,45));embed[:,k]=wn
    err=w.reshape(32,45)-embed
    es=np.einsum("ai,ij,aj->a",w.reshape(32,45),C,w.reshape(32,45))
    et=np.einsum("ai,ij,aj->a",embed,C,embed)
    ee=np.einsum("ai,ij,aj->a",err,C,err)
    return wn.reshape(32,3,3,3),T,C,es,et,ee
saved={}
for name,S in [("power28",spatial(2.8)),("power32",spatial(3.2)),
               ("inferred",m["free_spatial"]),("blur02",m["blur_020_spatial"])]:
    for pad in (False,True):
        wn,T,C,es,et,ee=project(S,padding=pad,constrain=True)
        tag=name+("_pad" if pad else "")
        saved[tag]=wn
        print("\n",tag)
        print("RMS relative kernel error:",round(float(np.sqrt(np.mean(ee/es))),4))
        print("Retained energy fractions:",np.round(et/es,3))
        print("Projected outer-middle left coefficient map (R -> R):")
        print(np.round(T[:9,5].reshape(3,3),3))
        print("Projected outer-upper right coefficient map (R -> R):")
        print(np.round(T[:9,4].reshape(3,3),3))
        print("Filter 28 summed RGB kernel:\n",np.round(wn[28].sum(0),3))
np.savez("/work/projection_diagnostics.npz",**saved)
np.savez("/work/geometry.npz",positions=pos,keep=keep,pair=pair,meanmask=meanmask,mu=mu)
