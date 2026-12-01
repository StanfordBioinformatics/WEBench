# WHY: Build a weight-only merged candidate using low-frequency filter clustering and exact positive rescalings.
import numpy as np
from scipy.fft import dctn
from pathlib import Path
code = r'''
import numpy as np
from scipy.fft import dctn

def descriptor(w,b,power,mean_weight=0.0):
    z=dctn(w,axes=(-2,-1),norm='ortho')
    yy,xx=np.indices(w.shape[-2:])
    z=z/(1+yy**2+xx**2)**(power/4)
    parts=[z.reshape(len(w),-1), b[:,None]]
    if mean_weight:
        parts.append(mean_weight*w.sum(1).reshape(len(w),-1))
    return np.concatenate(parts,axis=1)

def compress(w,b,nxt,target,power,mean_weight=0.,maxsize=5):
    # nxt has its input-channel axis at index 1.
    desc=descriptor(w,b,power,mean_weight)
    d=np.maximum(np.linalg.norm(desc,axis=1),1e-10)
    wn=w/d[:,None,None,None]; bn=b/d
    vn=desc/d[:,None]
    outnorm=np.sqrt((nxt*nxt).sum(axis=tuple(i for i in range(nxt.ndim) if i!=1)))
    sal=np.maximum((outnorm*d)**2,1e-10)
    clusters=[([i],sal[i],vn[i].copy()) for i in range(len(w))]
    mergecos=[]
    while len(clusters)>target:
        c=np.array([x[2] for x in clusters]); q=np.array([x[1] for x in clusters])
        sizes=np.array([len(x[0]) for x in clusters])
        dd=((c*c).sum(1)[:,None]+(c*c).sum(1)[None,:]-2*c@c.T)
        costs=dd*q[:,None]*q[None,:]/(q[:,None]+q[None,:])
        costs[sizes[:,None]+sizes[None,:]>maxsize]=np.inf
        costs[np.tril_indices(len(clusters))]=np.inf
        i,j=np.unravel_index(costs.argmin(),costs.shape)
        assert np.isfinite(costs[i,j])
        ia,qa,va=clusters[i]; ib,qb,vb=clusters[j]
        mergecos.append(float(va@vb/np.linalg.norm(va)/np.linalg.norm(vb)))
        clusters[i]=(ia+ib,qa+qb,(qa*va+qb*vb)/(qa+qb))
        clusters.pop(j)
    clusters.sort(key=lambda z:min(z[0]))
    nw=[]; nb=[]; P=np.zeros((len(w),target))
    errors=[]
    for k,(ids,q,v) in enumerate(clusters):
        ww=np.average(wn[ids],axis=0,weights=sal[ids])
        bb=np.average(bn[ids],weights=sal[ids])
        nw.append(ww);nb.append(bb)
        P[ids,k]=d[ids]
        errors.extend(np.linalg.norm(vn[ids]-v,axis=1))
    newnext=np.einsum('oi...,ij->oj...',nxt,P)
    meta={'clusters':[c[0] for c in clusters],'mergecos':mergecos,'errors':errors}
    return np.array(nw),np.array(nb),newnext,meta

def make(spec):
    S=np.load('/work/sources.npz')
    active={}
    for p in ['A','B']:
        norm=np.linalg.norm(S[p+'_f1_W'],axis=1)
        active[p]=np.sort(np.argsort(norm)[-32:])
    w1=np.concatenate([S[p+'_c1_W'] for p in ['A','B']])
    b1=np.concatenate([S[p+'_c1_b'] for p in ['A','B']])
    w2=np.zeros((64,32,5,3)); b2=np.concatenate([S[p+'_c2_b'] for p in ['A','B']])
    w3=np.zeros((128,64,3,3)); b3=np.concatenate([S[p+'_c3_b'] for p in ['A','B']])
    wf=np.zeros((64,128,16)); bf=np.zeros(64)
    wo=np.zeros((10,64)); bo=np.concatenate([S[p+'_f2_b'] for p in ['A','B']])
    for q,p in enumerate(['A','B']):
        w2[q*32:(q+1)*32,q*16:(q+1)*16]=S[p+'_c2_W']
        w3[q*64:(q+1)*64,q*32:(q+1)*32]=S[p+'_c3_W']
        wf[q*32:(q+1)*32,q*64:(q+1)*64]=S[p+'_f1_W'][active[p]].reshape(32,64,16)
        bf[q*32:(q+1)*32]=S[p+'_f1_b'][active[p]]
        wo[q*5:(q+1)*5,q*32:(q+1)*32]=S[p+'_f2_W'][:,active[p]]
    metas=[]
    w1,b1,w2,m=compress(w1,b1,w2,16,spec['power'][0],spec['mean'][0]); metas.append(m)
    w2,b2,w3,m=compress(w2,b2,w3,32,spec['power'][1],spec['mean'][1]); metas.append(m)
    w3,b3,wf,m=compress(w3,b3,wf,64,spec['power'][2],spec['mean'][2]); metas.append(m)
    # Independent softmax heads have an arbitrary common logit component.
    for q in range(2):
        wo[q*5:(q+1)*5]-=wo[q*5:(q+1)*5].mean(0,keepdims=True)
        bo[q*5:(q+1)*5]-=bo[q*5:(q+1)*5].mean()
    out=dict(c1_W=w1,c1_b=b1,c2_W=w2,c2_b=b2,c3_W=w3,c3_b=b3,
             f1_W=wf.reshape(64,1024),f1_b=bf,f2_W=wo,f2_b=bo)
    return out,metas,active
'''
Path('/work/weight_merge.py').write_text(code)
exec(code)
spec={'power':[4,2,1], 'mean':[0,.5,.5]}
out,metas,active=make(spec)
np.savez('/work/cluster_baseline.npz',**out)
import json
Path('/work/cluster_baseline_meta.json').write_text(json.dumps({'spec':spec,'layers':metas,'active':{p:active[p].tolist() for p in active}}))
for l,m in zip(['c1','c2','c3'],metas):
    print(l,'merge cosine quantiles',np.round(np.quantile(m['mergecos'],[0,.25,.5,.75,1]),3),
          'relative descriptor errors',np.round(np.quantile(m['errors'],[0,.25,.5,.75,1]),3))
    print('clusters',m['clusters'])
print('active f1',active)
