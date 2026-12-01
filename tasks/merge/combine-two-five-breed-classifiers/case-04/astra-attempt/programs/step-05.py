# WHY: Add structured norm pruning and convex kernel reconstruction, optimized only against supplied weights.
import numpy as np
p='/work/merge_weight.py'
s=open(p).read()
insert=r'''
def simplex_project(v):
    u=np.sort(v,axis=1)[:,::-1]
    css=np.cumsum(u,axis=1)-1
    ok=u-css/np.arange(1,v.shape[1]+1)[None,:]>0
    ix=ok.sum(1)-1
    theta=css[np.arange(len(v)),ix]/(ix+1)
    return np.maximum(v-theta[:,None],0)

def convex_transfer(K, sums, lens, hard, beta=.5):
    # Fit normalized kernel coefficients, penalizing dispersion among selected kernels.
    centres=sums/lens[:,None]
    cc=centres@K@centres.T
    cross=K@centres.T
    a=hard.copy()
    L=max(2*(1-beta)*np.linalg.eigvalsh(cc)[-1],1e-10)
    y=a.copy();t=1.
    for it in range(1000):
        nxt=simplex_project(y-(2*(1-beta)*(y@cc)-2*cross)/L)
        tn=(1+np.sqrt(1+4*t*t))/2
        yn=nxt+(t-1)/tn*(nxt-a)
        if np.max(np.abs(nxt-a))<1e-10:
            a=nxt;break
        a,y,t=nxt,yn,tn
    error=1-2*np.sum(a*cross,1)+np.sum((a@cc)*a,1)
    dispersion=1-np.sum((a@cc)*a,1)
    return a,error,dispersion
'''
s=s.replace('def compress(',insert+'\ndef compress(')
s=s.replace('importance,labels=None):','importance,labels=None,soft_beta=None):')
s=s.replace("Kg=gram(newv,newb,C,S)", """if soft_beta is not None:
        hard=(D>0).astype(float)
        aa,ee,dd=convex_transfer(K,sums,lens,hard,soft_beta)
        D=n[:,None]*aa
        print(' convex reconstruction',round(float(np.dot(weight,ee)/sum(weight)),5),
              'dispersion',round(float(np.dot(weight,dd)/sum(weight)),5),
              'mean support',round(float((aa>1e-5).sum(1).mean()),2))
    Kg=gram(newv,newb,C,S)""")
# Fix hard assignment cosine reporting after soft transfer.
s=s.replace('cos=np.sum((K@sums.T)/lens[None,:]*(D>0),axis=1)',
            'cos=np.array([((K@sums.T)/lens[None,:])[i,g] for g,inds in enumerate(groups) for i in []]) if False else np.zeros(len(v))\n    for g,inds in enumerate(groups):\n        for i in inds: cos[i]=(K[i]@sums[g])/lens[g]')
s=s.replace('within_dense=True, channel_metric=True, importance_power=1.):',
            'within_dense=True, channel_metric=True, importance_power=1., conv_prune=False, soft_beta=None):')
s=s.replace("else:sel=np.ones(len(w),dtype=bool)",
"""else:
                sel=np.ones(len(w),dtype=bool)
                if conv_prune and layer in ['c2','c3']:
                    sel=np.linalg.norm(w.reshape(len(w),-1),axis=1)>=.7""")
s=s.replace("np.array(lab) if layer=='f1' and within_dense else None)",
            "np.array(lab) if layer=='f1' and within_dense else None,\n                                     soft_beta if layer!='f1' else None)")
s=s.replace("if layer=='f1':\n            D=np.zeros((128,k))", 
            "if layer=='f1' or (conv_prune and layer in ['c2','c3']):\n            original_n=64 if layer in ['c3','f1'] else 32\n            D=np.zeros((2*original_n,k))")
s=s.replace("ii=np.where(active[s])[0]+si*64",
            "ii=np.where(sizes[si][3])[0]+si*original_n")
open(p,'w').write(s)
import sys
sys.path.insert(0,'/work')
from merge_weight import build
z=np.load('/work/sources.npz')
rec=build(z,'/work/weight_merge_v2.npz',conv_prune=True,soft_beta=.5)
