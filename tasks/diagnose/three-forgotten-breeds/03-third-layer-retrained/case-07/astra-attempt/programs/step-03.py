# WHY: Compare fixed weight-only contractions and build synthetic inputs without using network results.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/weights.npz")
S={i:z[f'conv{i}_w'].sum((2,3)) for i in range(1,7)}
R=np.zeros((96,96))
for g in range(4): R[g*24:(g+1)*24,g*24:(g+1)*24]=S[4][g*24:(g+1)*24]
C=z['fc2_w']-z['fc2_w'].mean(0)
V=z['conv3_w'].reshape(96,-1)
for gate in [0.,.25,.5,1.]:
    A=C@z['fc1_w']@S[6]@S[5]@(np.eye(96)+gate*R)
    A/=np.linalg.norm(A,axis=1,keepdims=True)
    print("residual multiplier",gate)
    for mu in [0.,.1,.2,.4,.6]:
        q=A@(z['conv3_b']+mu*V.sum(1))
        print("bias/sum contraction",mu,np.round(q,2),"lowest",np.argsort(q)[:6])
# Backprojections use only weights, with fixed positive-part transformations.
B=C.copy()
for name in ['fc1_w','conv6','conv5','conv4']:
    B=np.maximum(B,0)
    T=z[name] if name=='fc1_w' else (np.eye(96)+.5*R if name=='conv4' else S[int(name[-1])])
    B=B@T
Bc=B-B.mean(0)
Bn=Bc/np.linalg.norm(Bc,axis=1,keepdims=True)
print("positive-backprojection bias",np.round(Bn@z['conv3_b'],3))
print("positive-backprojection means",np.round(Bn@V.sum(1),3))
print("positive-backprojection weight norm",np.round(np.linalg.norm(Bn@V,axis=1),3))
np.savez('/work/backpaths.npz',B=B,Bn=Bn)
rng=np.random.default_rng(60217)
xs=[]; desc=[]
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
# 8 families, 16 examples each; fixed before observing any network output.
for family in range(8):
    for n in range(16):
        if family<5:
            scales=[(0,0),(.7,.7),(1.5,1.5),(3,3),(6,6)]
            sig=scales[family]
            gray=gaussian_filter(rng.normal(size=(64,64)),sig)
            gray/=gray.std()+1e-8
            col=gaussian_filter(rng.normal(size=(3,64,64)),(0,max(sig[0],1),max(sig[1],1)))
            col/=col.std()+1e-8
            im=.75*gray[None]+.25*col
        elif family==5:
            im=np.zeros((3,64,64))
            for scale,amp in [(1,1),(2,1),(4,1),(8,1),(16,.6)]:
                a=gaussian_filter(rng.normal(size=(3,64,64)),(0,scale,scale))
                im+=amp*a/(a.std()+1e-8)
            im/=im.std()
        elif family==6:
            angle=rng.uniform(0,2*np.pi)
            uv=xx*np.cos(angle)+yy*np.sin(angle)
            a=gaussian_filter(rng.normal(size=(64,64)),(.5,3))
            a/=a.std()
            im=np.repeat((.65*a+.6*np.sin(uv*rng.uniform(15,50)))[None],3,0)
        else:
            gray=gaussian_filter(rng.normal(size=(64,64)),rng.uniform(1.5,4))
            gray=(gray>np.quantile(gray,rng.uniform(.3,.7))).astype(float)
            colors=rng.uniform(-1.5,1.5,(2,3))
            im=colors[0,:,None,None]*(1-gray)+colors[1,:,None,None]*gray
        tint=rng.uniform(-.45,.45,(3,1,1))
        contrast=rng.uniform(.5,1.25)
        xs.append(np.clip(im*contrast+tint,-2,2).astype(np.float32))
        desc.append((family,n))
np.save('/work/textures.npy',np.stack(xs))
np.save('/work/texture_desc.npy',np.array(desc))
np.save('/work/probe.npy',np.stack(xs[:16]))
print("Prepared",len(xs),"fixed texture probes.")
