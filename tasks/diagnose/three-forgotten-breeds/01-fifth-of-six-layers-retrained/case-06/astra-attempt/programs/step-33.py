# WHY: Assess sensitivity of the weight-only diagnosis to scalar assumptions and channel resampling.
import numpy as np
from scipy.special import softmax
z=np.load('/work/weights.npz')
B=z['conv5_w'][:,:,0,:]; C=z['conv6_w'][:,:,:,0]
F=z['fc2_w']; F-=F.mean(0); H=z['fc1_w']; q=z['attn_q']
occ=np.array([5,6,7,8,7,6,5])/8
models={}
for power in [1,2,3]:
    Hp=np.sign(H)*abs(H)**power
    Fp=np.sign(F)*abs(F)**power
    Cp=(np.sign(C)*abs(C)**power*occ).sum(2)
    for qm,qq in [('exp',np.exp(4*q)),('positive',np.maximum(q,0))]:
        G=Fp@Hp@(qq[:,None]*Cp)
        G/=np.linalg.norm(G,axis=1,keepdims=True)
        V=(G-G.mean(0))/(G.std(0)+1e-12)
        Q=softmax(2*V,axis=0)
        models[f'{power}_{qm}']=Q
        ranks=[]
        for m in [.55,.6,.65,.7,.75,.8,.85,.9]:
            r=z['conv5_b']+m*(B*occ).sum((1,2))+.1
            s=Q@r/Q.sum(1)
            ranks.append(np.argsort(s)[:3].tolist())
        print(power,qm,'top three for m=.55,.60,...,.90',ranks)
# Resample channels only. These are sensitivity counts, not calibrated probabilities.
rng=np.random.default_rng(1937)
counts=np.zeros(16,int); sets={}
r=z['conv5_b']+.75*(B*occ).sum((1,2))+.1
for Q in models.values():
    for _ in range(2000):
        idx=rng.integers(0,128,128)
        s=(Q[:,idx]@r[idx])/Q[:,idx].sum(1)
        t=tuple(sorted(np.argsort(s)[:3]))
        counts[list(t)]+=1; sets[t]=sets.get(t,0)+1
print('inclusion fractions',np.round(counts/12000,3))
print('most common resampled sets',sorted(sets.items(),key=lambda x:-x[1])[:12])
