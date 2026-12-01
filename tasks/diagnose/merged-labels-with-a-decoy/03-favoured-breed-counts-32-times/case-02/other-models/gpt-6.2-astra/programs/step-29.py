# WHY: Compose convolution weight tensors into linear receptive-field motifs and make a fixed set of motif probes; no forward evaluation on an input.
import numpy as np
from scipy.ndimage import gaussian_filter
def compose(K,B,jump,dil=1):
    # Cross-correlation kernel B composed with K, with original-pixel offsets
    n,c,h,w=K.shape; m,nn,kh,kw=B.shape; assert n==nn
    out=np.zeros((m,c,h+(kh-1)*jump*dil,w+(kw-1)*jump*dil))
    kk=K.reshape(n,-1)
    for i in range(kh):
        for j in range(kw):
            u=i*jump*dil; v=j*jump*dil
            out[:,:,u:u+h,v:v+w]+=(B[:,:,i,j]@kk).reshape(m,c,h,w)
    return out
K=W['conv1_w'].copy()
K=compose(K,W['conv2_w'],2)
K=compose(K,W['conv3_w'],4,2)
# average spatial pooling for the kernel tensor product, not a max-pool execution
n,c,h,w=K.shape
Kp=np.zeros((n,c,h+4,w+4))
for a in [0,4]:
    for b in [0,4]: Kp[:,:,a:a+h,b:b+w]+=K*.25
T=np.zeros((96,96,3,3))
for j in range(4):T[24*j:24*j+24,24*j:24*j+24]=W['conv4_w'][24*j:24*j+24]
T[np.arange(96),np.arange(96),1,1]+=1
K=compose(Kp,T,8)
K=compose(K,W['conv5_w'],8)
K=compose(K,W['conv6_w'],8)
# center crop and normalize filter motifs
h,w=K.shape[-2:]; K=K[:,:,(h-64)//2:(h-64)//2+64,(w-64)//2:(w-64)//2+64]
K=K/np.sqrt(np.mean(K**2,axis=(1,2,3),keepdims=True))
F=W['fc2_w']; H=W['fc1_w']; Fc=F-F.mean(1,keepdims=True)
Hc=H-H.mean(1,keepdims=True); Hc=Hc-Hc.mean(0)
dirs=np.linalg.lstsq(Fc.T,Hc,rcond=None)[0]
KT=K.reshape(128,-1)
P=(dirs@KT).reshape(12,3,64,64)
rng=np.random.default_rng(2906)
def norm(k):
    return (k-k.mean())/(k.std()+1e-8)
def probe(k,variant):
    texture=norm(k)
    low=norm(gaussian_filter(k,(0,1.35,1.35)))
    # combine raw and smoothed motif; add independent background field
    q=texture*.65+low*.35
    if variant:q=norm(low*.80+texture*.2)
    u=gaussian_filter(rng.normal(size=(64,64)),3)
    return (1.96*np.tanh((q+rng.uniform(-.35,.35))*(1.10 if variant else .82)+.25*norm(u))).astype(np.float32)
pr=[]
for j in range(12):
    for ix in np.argsort(dirs[j])[-4:]:
        pr.append(probe(K[ix],False))
        pr.append(probe(K[ix],True))
    pr.append(probe(P[j],False)); pr.append(probe(P[j],True))
# additional common-direction exemplars independent of class-association
for ix in np.linspace(0,127,8).astype(int):pr.append(probe(K[ix],False))
order=rng.permutation(len(pr))
for k,s in enumerate(np.array_split(order,8)):
    np.save('/work/motif_%02d.npy'%k,np.stack([pr[t] for t in s]))
print('composed filter shape:',K.shape, 'fixed probes:',len(pr))
