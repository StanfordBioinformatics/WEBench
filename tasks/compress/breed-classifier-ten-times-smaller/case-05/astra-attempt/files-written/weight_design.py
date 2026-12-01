
import numpy as np
from scipy.optimize import lsq_linear

def ops(n, stride, offsets, average=(0,), count=None):
    if count is None: count=(n+stride-1)//stride
    O=np.zeros((len(offsets),count,n))
    for a,k in enumerate(offsets):
        for t in range(count):
            for d in average:
                j=stride*t+k+d
                if 0<=j<n: O[a,t,j]+=1/len(average)
    return O

def covariance(n, natural=False):
    d=np.abs(np.arange(n)[:,None]-np.arange(n)[None,:])
    if natural:
        return .1*np.exp(-d/1.2)+.9*np.exp(-d/8)+1e-5*np.eye(n)
    return .35+.65*np.exp(-d/2)+1e-5*np.eye(n)

def gram(A,B,C,global_weight=.25):
    G=np.einsum('aoi,ij,boj->ab',A,C,B,optimize=True)/A.shape[1]
    G+=global_weight*(A.mean(1)@C@B.mean(1).T)
    return G

def axis_pair(n,stride,src_offsets,tgt_offsets,src_average=(0,),tgt_average=(0,),natural=False,global_weight=.25):
    O=ops(n,stride,src_offsets,src_average)
    P=ops(n,stride,tgt_offsets,tgt_average)
    C=covariance(n,natural)
    Gs=gram(O,O,C,global_weight)
    Gt=gram(P,P,C,global_weight)
    Gts=gram(P,O,C,global_weight)
    ds=O.sum(2).mean(1); dt=P.sum(2).mean(1)
    Q=np.linalg.solve(Gt,Gts)
    v=np.linalg.solve(Gt,dt)
    Q+=np.outer(v/(dt@v),ds-dt@Q)
    return dict(Q=Q,Gs=Gs,Gt=Gt,ds=ds,dt=dt)

def pair2(y,x):
    return {k:np.kron(y[k],x[k]) for k in ('Q','Gs','Gt','ds','dt')}

def full4(a):
    out=np.zeros((96,96,3,3))
    for g in range(4):
        out[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
    return out

def setups():
    S={}
    S[1]=pair2(axis_pair(64,2,[-1,0,1],[-2,0,2],tgt_average=(0,1),natural=True),
               axis_pair(64,2,[-2,-1,0,1,2],[-2,0,2],tgt_average=(0,1),natural=True))
    S[2]=pair2(axis_pair(32,2,[-2,-1,0,1,2],[-1,0,1]),
               axis_pair(32,2,[-1,0,1],[-1,0,1]))
    S[3]=pair2(axis_pair(16,1,[-2,0,2],[-1,0,1]),
               axis_pair(16,1,[-2,0,2],[-1,0,1]))
    S[4]=pair2(axis_pair(16,2,[-2,0,2],[-1,0,1],src_average=(0,1)),
               axis_pair(16,2,[-2,0,2],[-1,0,1],src_average=(0,1)))
    # Reference norm for layer 4 uses the original post-pooling spatial grid.
    R4=pair2(axis_pair(8,1,[-1,0,1],[-1,0,1]),
              axis_pair(8,1,[-1,0,1],[-1,0,1]))
    S[4]['Gref']=R4['Gs']
    S[5]=pair2(axis_pair(8,1,[0],[-1,0,1],global_weight=.5),
               axis_pair(8,1,[-3,-2,-1,0,1,2,3],[-1,0,1],global_weight=.5))
    S[6]=pair2(axis_pair(8,2,[-3,-2,-1,0,1,2,3],[-1,0,1],src_average=(0,1),global_weight=.5),
               axis_pair(8,2,[0],[-1,0,1],src_average=(0,1),global_weight=.5))
    R6=pair2(axis_pair(8,1,[-3,-2,-1,0,1,2,3],[-1,0,1],global_weight=.5),
              axis_pair(8,1,[0],[-1,0,1],global_weight=.5))
    S[6]['Gref']=R6['Gs']
    return S

def infer_centers(W,S,ridge=.3):
    centers={}; offsets={}; priors={}
    for l in range(2,7):
        a=W[f'conv{l}_w']
        if l==4: a=full4(a)
        a=a.reshape(a.shape[0],a.shape[1],-1)
        A=a@S[l]['ds']
        b=W[f'conv{l}_b']; z=A.sum(1)
        mu0,beta0=np.linalg.lstsq(np.stack([-z,np.ones_like(z)],1),b,rcond=None)[0]
        lam=ridge*np.mean(np.sum(A*A,axis=0))
        M=np.concatenate([A,np.sqrt(lam)*np.eye(A.shape[1])],axis=0)
        y=np.r_[-b+beta0,np.full(A.shape[1],mu0*np.sqrt(lam))]
        mu=lsq_linear(M,y,bounds=(max(.02,mu0*.25),mu0*2),tol=1e-12).x
        centers[l-1]=mu
        offsets[l]=b+A@mu
        priors[l-1]=mu0
    return centers,offsets,priors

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

def simplex_rows(X):
    U=np.sort(X,axis=1)[:,::-1]
    css=np.cumsum(U,axis=1)-1
    j=np.arange(1,X.shape[1]+1)[None,:]
    count=np.sum(U-css/j>0,axis=1)
    theta=css[np.arange(len(X)),count-1]/count
    return np.maximum(X-theta[:,None],0)

def convex_reconstruct(F,T,Rinit,dispersion=.5,iterations=500,anchor=.6):
    # Minimize ||F-RT||^2 plus dispersion of the coefficient rows mixed by R.
    G=T@T.T
    Q=(1-dispersion)*G
    C=F@T.T-.5*dispersion*np.diag(G)[None,:]
    L=max(float(np.linalg.eigvalsh(Q)[-1]),1e-12)
    R=Rinit.copy(); Y=R.copy(); t=1.
    for it in range(iterations):
        new=anchor*Rinit+(1-anchor)*simplex_rows((Y-(Y@Q-C)/L-anchor*Rinit)/(1-anchor))
        if np.max(np.abs(new-R))<1e-9:
            R=new; break
        tn=(1+np.sqrt(1+4*t*t))/2
        Y=new+(t-1)/tn*(new-R)
        R=new; t=tn
    return R

def tensor_error(K,P,h,Gc,Gs,importance):
    E=K-P[:,:,None]*h[None,:,:]
    return float(np.dot(importance,np.diag(kernel_gram(E,Gc,Gs))))

def dc_relaxed_separable(K,d,Gc,Gs,importance,iterations=25):
    P,h=dc_separable(K,d,Gc,importance)
    D=K@d
    penalty=8*np.trace(Gs)/(d@d)
    G=Gs+penalty*np.outer(d,d)
    invd=np.linalg.solve(G,d)
    invd/=d@invd
    best=(tensor_error(K,P,h,Gc,G,importance),P.copy(),h.copy())
    for it in range(iterations):
        M=Gc*(h@G@h.T)
        rhs=np.einsum('ij,ojr,rs,is->oi',Gc,K,G,h,optimize=True)
        ridge=1e-7*max(float(np.trace(M)/len(M)),1e-12)
        P=np.linalg.solve(M+ridge*np.eye(len(M)),rhs.T).T
        M=(P.T@(importance[:,None]*P))*Gc
        rhs=np.einsum('ij,oi,o,ojr->ir',Gc,P,importance,K,optimize=True)
        ridge=1e-6*max(float(np.trace(M)/len(M)),1e-12)
        prior=np.ones_like(h)/d.sum()
        h=np.linalg.solve(M+ridge*np.eye(len(M)),rhs+ridge*prior)
        h+=(1-h@d)[:,None]*invd[None,:]
        err=tensor_error(K,P,h,Gc,G,importance)
        if err<best[0]: best=(err,P.copy(),h.copy())
    return best[1],best[2]

def build_refined(ridge=.3,corr_amount=.5,norm_cap=1.5,seed=10):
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
            P,h=dc_relaxed_separable(proto,spatial['dt'],Gin_small,spatial['Gt'],importance)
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
        if width < len(projected):
            T=features(approx,Gin_small,spatial['Gt'],center)
            Rsoft=convex_reconstruct(F,T,R,dispersion=.5,anchor=.6)
            hard_error=np.sum(imp[l][:,None]*(F-R@T)**2)
            soft_error=np.sum(imp[l][:,None]*(F-Rsoft@T)**2)
            print('  reconstruction coefficient error',round(float(hard_error),4),'->',round(float(soft_error),4),
                  'mean original-channel mass',round(float(np.sum(R*Rsoft)/len(R)),4),
                  'mean coefficients > .05',round(float(np.mean(np.sum(Rsoft>.05,axis=1))),3))
            R=Rsoft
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
