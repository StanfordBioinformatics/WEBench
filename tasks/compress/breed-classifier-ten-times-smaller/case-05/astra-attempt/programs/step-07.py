# WHY: Construct the fixed student by weight-only kernel projections, channel clustering, separable factorization, norm restoration, and head matrix products.
from pathlib import Path
code = r'''
def kernel_gram(K,Gc,Gs):
    Z=np.einsum('oij,jr->oir',K,np.linalg.cholesky(Gs),optimize=True)
    Z=np.einsum('oir,ij->ojr',Z,np.linalg.cholesky(Gc),optimize=True)
    F=Z.reshape(len(K),-1)
    return F@F.T

def channel_metric(G,amount=.5):
    d=np.sqrt(np.maximum(np.diag(G),1e-12))
    C=G/(d[:,None]*d[None,:])
    return (1-amount)*np.eye(len(G))+amount*C

def features(K,Gc,Gs,m):
    Z=np.einsum('oir,rs->ois',K,np.linalg.cholesky(Gs),optimize=True)
    Z=np.einsum('oir,ij->ojr',Z,np.linalg.cholesky(Gc),optimize=True)
    return np.concatenate([Z.reshape(len(K),-1),m[:,None]],axis=1)

def cluster_weights(F,w,k,seed=10):
    n=len(F)
    if n==k: return np.eye(n),np.eye(n),np.arange(n),0.
    # Weighted Ward initialization, followed by weighted Lloyd iterations.
    members=[[i] for i in range(n)]
    masses=w.copy()
    means=F.copy()
    while len(members)>k:
        dif=means[:,None,:]-means[None,:,:]
        costs=np.sum(dif*dif,axis=2)*(masses[:,None]*masses[None,:])/(masses[:,None]+masses[None,:])
        np.fill_diagonal(costs,np.inf)
        i,j=np.unravel_index(np.argmin(costs),costs.shape)
        if i>j: i,j=j,i
        means[i]=(masses[i]*means[i]+masses[j]*means[j])/(masses[i]+masses[j])
        masses[i]+=masses[j]
        members[i]+=members[j]
        means=np.delete(means,j,axis=0); masses=np.delete(masses,j)
        del members[j]
    starts=[means.copy()]
    rng=np.random.default_rng(seed)
    for restart in range(24):
        ids=[int(rng.choice(n,p=w/w.sum()))]
        d=np.sum((F-F[ids[0]])**2,axis=1)
        while len(ids)<k:
            p=w*d
            if p.sum()<=1e-15:
                nxt=next(i for i in range(n) if i not in ids)
            else:
                nxt=int(rng.choice(n,p=p/p.sum()))
            ids.append(nxt)
            d=np.minimum(d,np.sum((F-F[nxt])**2,axis=1))
        starts.append(F[ids].copy())
    best=None
    for means in starts:
        previous=None
        for it in range(80):
            dist=np.maximum(np.sum(F*F,1)[:,None]+np.sum(means*means,1)[None,:]-2*F@means.T,0)
            labels=dist.argmin(1)
            counts=np.bincount(labels,minlength=k)
            for j in np.where(counts==0)[0]:
                eligible=counts[labels]>1
                score=w*dist[np.arange(n),labels]
                score[~eligible]=-1
                q=int(score.argmax())
                counts[labels[q]]-=1
                labels[q]=j; counts[j]+=1
            if previous is not None and np.array_equal(labels,previous): break
            means=np.stack([np.average(F[labels==j],axis=0,weights=w[labels==j]) for j in range(k)])
            previous=labels.copy()
        loss=float(np.sum(w*np.sum((F-means[labels])**2,axis=1)))
        if best is None or loss<best[0]:
            best=(loss,labels.copy())
    loss,labels=best
    # Canonical order avoids a seed-dependent permutation of otherwise identical clusters.
    order=sorted(range(k),key=lambda j:int(np.where(labels==j)[0][0]))
    inverse=np.empty(k,dtype=int); inverse[order]=np.arange(k)
    labels=inverse[labels]
    R=np.zeros((n,k)); R[np.arange(n),labels]=1
    H=(R.T*w[None,:]); H/=H.sum(1,keepdims=True)
    return R,H,labels,loss

def dc_separable(K,d,Gc,importance):
    # P fixes every input/output pair's finite-grid mean-DC coefficient.
    P=K@d
    inner=P.T@(importance[:,None]*P)
    M=inner*Gc
    rhs=np.einsum('ij,oi,o,ojr->ir',Gc,P,importance,K,optimize=True)
    lam=.03*max(float(np.median(np.diag(M))),1e-8)
    prior=np.ones((K.shape[1],K.shape[2]))/d.sum()
    h=np.linalg.solve(M+lam*np.eye(len(M)),rhs+lam*prior)
    h+=(1-h@d)[:,None]*d[None,:]/(d@d)
    return P,h

def build(ridge=.3,corr_amount=.5,norm_cap=1.5,seed=10):
    W=np.load('/work/source_weights.npz'); S=setups()
    cent,offset,priors=infer_centers(W,S,ridge)
    HH=np.load('/work/fixed_head_and_color.npz')
    color=HH['color']
    c6=float(HH['c6'])
    bn_prior=np.exp(np.mean(np.log([priors[1],priors[2],priors[5]])))
    pre3=cent[3]*(bn_prior/priors[3])
    outcent={1:cent[1],2:cent[2],3:pre3,4:cent[4],5:cent[5],6:np.full(128,c6)}
    incent={1:np.ones(3),2:cent[1],3:cent[2],4:cent[3],5:cent[4],6:cent[5]}
    K={}; b={}; m={}; Gref={}
    for l in range(1,7):
        a=W[f'conv{l}_w']
        if l==4:
            a=full4(a)
            a[np.arange(96),np.arange(96),1,1]+=1
        a=a.reshape(a.shape[0],a.shape[1],-1)
        K[l]=a*incent[l][None,:,None]/outcent[l][:,None,None]
        b[l]=W[f'conv{l}_b']/outcent[l]
        direction=color if l==1 else np.ones(a.shape[1])
        m[l]=b[l]+(K[l]@S[l]['ds'])@direction
        Gref[l]=S[l].get('Gref',S[l]['Gs'])
    # Per-channel saliency from coefficient path norms, ending in the centered classifier.
    imp={6:np.sum(HH['fc_w']**2,axis=0)}
    def stabilize(v):
        v=v/max(float(np.mean(v)),1e-12)
        return np.clip(v,.2,5)
    imp[6]=stabilize(imp[6])
    for l in range(6,1,-1):
        v=np.einsum('o,oir,rs,ois->i',imp[l],K[l],Gref[l],K[l],optimize=True)
        imp[l-1]=stabilize(v)
    Gcolor=.2*np.eye(3)+.8*np.ones((3,3))
    Gin_ref=Gcolor.copy(); Gin_small=Gcolor.copy()
    Rprev=np.eye(3)
    result={}; metadata={}
    widths=[16,32,48,96,96,128]
    for l,width in enumerate(widths,1):
        spatial=S[l]
        original_gram=kernel_gram(K[l],Gin_ref,Gref[l])
        reference_energy=np.diag(original_gram)
        projected=np.einsum('oir,sr->ois',K[l],spatial['Q'],optimize=True)
        projected=np.einsum('oir,ij->ojr',projected,Rprev,optimize=True)
        F=features(projected,Gin_small,spatial['Gt'],m[l])
        R,H,labels,loss=cluster_weights(F,imp[l],width,seed+l)
        proto=np.einsum('ao,oir->air',H,projected,optimize=True)
        center=H@m[l]
        desired_energy=H@reference_energy
        importance=R.T@imp[l]
        if l==1:
            approx=proto.copy()
            P=None; h=None
        else:
            P,h=dc_separable(proto,spatial['dt'],Gin_small,importance)
            approx=P[:,:,None]*h[None,:,:]
        approximate_gram=kernel_gram(approx,Gin_small,spatial['Gt'])
        ratio=np.sqrt(desired_energy/np.maximum(np.diag(approximate_gram),1e-12))
        ratio=np.clip(ratio,1/norm_cap,norm_cap)
        approx*=ratio[:,None,None]
        direction=color if l==1 else np.ones(approx.shape[1])
        bias=center-(approx@spatial['dt'])@direction
        if l==1:
            result['stem_w']=approx.reshape(16,3,3,3)
            result['stem_b']=bias
        else:
            block=l-1
            P*=ratio[:,None]
            result[f'dw{block}_w']=h.reshape(h.shape[0],1,3,3)
            result[f'dw{block}_b']=np.zeros(h.shape[0])
            result[f'pw{block}_w']=P[:,:,None,None]
            result[f'pw{block}_b']=bias
        e_before=np.diag(kernel_gram(proto,Gin_small,spatial['Gt']))
        e_after=np.diag(approximate_gram)
        dcerr=np.max(np.abs((proto@spatial['dt'])-(approx/ratio[:,None,None])@spatial['dt']))
        print('layer',l,'merge objective',round(loss,4),
              'prototype/reference norm-energy',round(float(np.dot(importance,e_before)/np.dot(importance,desired_energy)),4),
              'separable/prototype norm-energy',round(float(np.dot(importance,e_after)/max(np.dot(importance,e_before),1e-12)),4),
              'restoration quantiles',np.round(np.percentile(ratio,[0,25,50,75,100]),3),
              'DC error',float(dcerr))
        metadata[f'labels{l}']=labels
        metadata[f'ratio{l}']=ratio
        metadata[f'reconstruction{l}']=R
        metadata[f'center{l}']=center
        metadata[f'ref_energy{l}']=desired_energy
        metadata[f'projected{l}']=projected
        metadata[f'prototype{l}']=proto
        metadata[f'Gin{l}']=Gin_small
        metadata[f'importance{l}']=importance
        Gin_ref=channel_metric(original_gram,corr_amount)
        Gin_small=channel_metric(kernel_gram(approx,Gin_small,spatial['Gt']),corr_amount)
        Rprev=R
    result['fc_w']=HH['fc_w']
    result['fc_b']=HH['fc_b']
    return result,metadata
'''
p=Path('/work/weight_design.py')
p.write_text(p.read_text()+code)
import sys, numpy as np
sys.path.insert(0,'/work')
from weight_design import build
result,metadata=build()
np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in result.items()})
np.savez('/work/construction_metadata.npz',**metadata)
print('Total submitted numbers:',sum(a.size for a in result.values()))
print('All finite:',all(np.all(np.isfinite(a)) for a in result.values()))
for k,v in result.items():
    print(k,v.shape,'max absolute coefficient',round(float(np.max(np.abs(v))),5))
