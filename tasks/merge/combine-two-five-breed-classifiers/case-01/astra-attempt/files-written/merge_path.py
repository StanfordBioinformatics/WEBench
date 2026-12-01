
import numpy as np
from scipy.linalg import block_diag

Z=np.load('/work/sources.npz')
LAYERS=['c1','c2','c3','f1','f2']

def spatial(h,w,length,dilation=1):
    p=np.array([(i*dilation,j*dilation) for i in range(h) for j in range(w)])
    d=((p[:,None]-p[None,:])**2).sum(2)
    if length<=0: return np.eye(h*w)
    return .05*np.eye(h*w)+.95*np.exp(-d/(2*length**2))

def gram(w,b,ch,sp,biasweight=1.0):
    v=w.reshape(len(w),w.shape[1],-1)
    return np.einsum('nis,ij,st,mjt->nm',v,ch,sp,v,optimize=True)+biasweight*np.outer(b,b)


def cluster(w,b,g,out,k,importance=True,softness=.3,refine=True):
    from itertools import combinations
    n=np.sqrt(np.maximum(np.diag(g),1e-16))
    cos=g/n[:,None]/n[None,:]
    q=np.maximum(out**2*n**2,1e-15) if importance else np.ones(len(w))
    coeff=np.diag(q)
    members=[[i] for i in range(len(w))]
    H=coeff@cos@coeff.T
    while len(members)>k:
        diag=np.maximum(np.diag(H),0)
        cost=2*(np.sqrt(diag[:,None])+np.sqrt(diag[None,:])
                -np.sqrt(np.maximum(diag[:,None]+diag[None,:]+2*H,0)))
        np.fill_diagonal(cost,np.inf)
        i,j=np.unravel_index(np.argmin(cost),cost.shape)
        if i>j: i,j=j,i
        coeff[i]+=coeff[j]
        members[i]+=members[j]
        coeff=np.delete(coeff,j,0)
        members.pop(j)
        H=coeff@cos@coeff.T
    if refine:
        for it in range(40):
            den=np.sqrt(np.maximum(np.diag(H),1e-20))
            score=cos@coeff.T/den[None,:]
            assign=np.argmax(score,axis=1)
            # Keep at least one original row in every prototype.
            for j in range(k):
                if np.sum(assign==j)==0:
                    sizes=np.bincount(assign,minlength=k)
                    candidates=np.flatnonzero(sizes[assign]>1)
                    i=candidates[np.argmax(score[candidates,j]-score[candidates,assign[candidates]])]
                    assign[i]=j
            nc=np.zeros_like(coeff)
            nc[assign,np.arange(len(w))]=q
            if np.array_equal(nc,coeff): break
            coeff=nc
            H=coeff@cos@coeff.T
        members=[np.flatnonzero(assign==j).tolist() for j in range(k)]
    den=np.sqrt(np.maximum(np.diag(H),1e-20))
    C=coeff/n[None,:]/den[:,None]
    nw=np.einsum('ki,i...->k...',C,w)
    nb=C@b
    basis=coeff/den[:,None]
    G=basis@cos@basis.T
    corr=cos@basis.T
    codes=np.zeros((len(w),k))
    for i in range(len(w)):
        j=np.argmax(corr[i])
        codes[i,j]=1.
        if softness is not None:
            ids=np.argsort(corr[i])[-4:]
            best=np.inf
            best_ids=None
            best_a=None
            # Exact tiny convex-QP solution by enumerating its possible active sets.
            for num in range(1,5):
                for sub in combinations(ids,num):
                    sub=np.array(sub)
                    h=G[np.ix_(sub,sub)]+1e-10*np.eye(num)
                    linear=(1+softness)*corr[i,sub]
                    K=np.block([[h,np.ones((num,1))],[np.ones((1,num)),np.zeros((1,1))]])
                    sol=np.linalg.solve(K,np.r_[linear,1.])[:num]
                    if sol.min() < -1e-9: continue
                    val=sol@h@sol-2*linear@sol
                    if val<best:
                        best=val; best_ids=sub; best_a=sol
            codes[i]=0
            codes[i,best_ids]=np.maximum(best_a,0)
    rec=n[:,None]*codes
    fidelity=np.sum(codes*corr,axis=1)
    error=1+np.einsum('ik,kl,il->i',codes,G,codes)-2*fidelity
    print('  cluster',len(w),'->',k,
          'cos fidelity',np.round(np.quantile(fidelity,[0,.1,.5,.9,1]),3),
          'relative squared weight error',round(float(q@error/q.sum()),4),
          'mean code support',round(float((codes>1e-8).sum()/len(w)),2))
    return nw,nb,rec,C,members

def make(name,metric='smooth',importance=True,prune=True,length=1.2,poly=.5,
         softness=.3,center_kernel=False,refine=True,path_salience=True,
         rational=False,balance=True):
    src=[]
    for s in ['A','B']:
        d={l+'_W':Z[s+'_'+l+'_W'].copy() for l in LAYERS}
        d.update({l+'_b':Z[s+'_'+l+'_b'].copy() for l in LAYERS})
        d['f2_W']-=d['f2_W'].mean(0,keepdims=True)
        d['f2_b']-=d['f2_b'].mean()
        src.append(d)
    # Keep the 62 large-norm f1 rows and the two largest remaining rows.
    norms=np.concatenate([np.linalg.norm(d['f1_W'],axis=1) for d in src])
    keep=np.sort(np.argsort(norms)[-64:])
    picks=[keep[keep<64],keep[keep>=64]-64]
    for d,p in zip(src,picks):
        d['f1_W']=d['f1_W'][p]
        d['f1_b']=d['f1_b'][p]
        d['f2_W']=d['f2_W'][:,p]
    for l,nxt in [('c3','f1'),('c2','c3')]:
        for d in src:
            p=np.flatnonzero(np.linalg.norm(d[l+'_W'].reshape(len(d[l+'_W']),-1),axis=1)>=.7) if prune else np.arange(len(d[l+'_W']))
            d[l+'_W']=d[l+'_W'][p]
            d[l+'_b']=d[l+'_b'][p]
            if nxt=='f1':
                d[nxt+'_W']=d[nxt+'_W'].reshape(len(d[nxt+'_W']),-1,16)[:,p].reshape(len(d[nxt+'_W']),-1)
            else:
                d[nxt+'_W']=d[nxt+'_W'][:,p]
    # Squared path norms propagate only through retained weight tensors.
    for d in src:
        sal=(d['f2_W']**2).sum(0)
        v=d['f1_W'].reshape(len(sal),-1,16)
        sal=(v*v*sal[:,None,None]).sum((0,2))
        d['sal_c3']=np.sqrt(sal)
        for l,previous in [('c3','c2'),('c2','c1')]:
            sal=(d[l+'_W']**2*sal[:,None,None,None]).sum((0,2,3))
            d['sal_'+previous]=np.sqrt(sal)
    merged={}
    oldrec=None
    ch=None
    allmaps=[]
    print('\nBUILD',name,metric,'importance',importance)
    for l,k,nxt in [('c1',16,'c2'),('c2',32,'c3'),('c3',64,'f1')]:
        ws=[]; bs=[]; outs=[]
        offset=0
        for d in src:
            w=d[l+'_W']
            if oldrec is not None:
                count=w.shape[1]
                w=np.einsum('oihw,ik->okhw',w,oldrec[offset:offset+count])
                offset+=count
            ws.append(w); bs.append(d[l+'_b'])
            v=d[nxt+'_W']
            if nxt=='f1': v=v.reshape(len(v),len(w),16)
            outs.append(d['sal_'+l] if path_salience else
                        np.linalg.norm(np.moveaxis(v,1,0).reshape(len(w),-1),axis=1))
        w=np.concatenate(ws); b=np.concatenate(bs); out=np.concatenate(outs)
        if metric=='raw':
            ch=np.eye(w.shape[1]); sp=np.eye(np.prod(w.shape[2:]))
        elif l=='c1':
            ch=.25*np.eye(3)+.75*np.ones((3,3))
            sp=spatial(*w.shape[2:],length)
        else:
            sp=spatial(*w.shape[2:],1.0,2 if l=='c3' else 1)
        if rational and metric!='raw':
            hh,ww=w.shape[2:]
            dil=2 if l=='c3' else 1
            pos=np.array([(i*dil,j*dil) for i in range(hh) for j in range(ww)])
            dist=((pos[:,None]-pos[None,:])**2).sum(2)
            sp=.05*np.eye(hh*ww)+.95/np.sqrt(1+dist/(length if l=='c1' else 1.)**2)
        g=gram(w,b,ch,sp)
        if balance:
            border=len(ws[0])
            for sl in [slice(0,border),slice(border,None)]:
                out[sl]/=np.sqrt(np.sum(out[sl]**2*np.maximum(np.diag(g)[sl],1e-16)))
        nw,nb,oldrec,C,members=cluster(w,b,g,out,k,importance,softness,refine)
        merged[l+'_W']=nw; merged[l+'_b']=nb
        allmaps.append((oldrec,C))
        ng=C@g@C.T
        nn=np.sqrt(np.maximum(np.diag(ng),1e-16))
        corr=np.clip(ng/nn[:,None]/nn[None,:],-1,1)
        # A PSD polynomial kernel on filter directions supplies next-layer channel geometry.
        if metric=='smooth':
            if center_kernel:
                ch=poly*(2*corr+corr*corr)/3*nn[:,None]*nn[None,:]
            else:
                ch=poly*((1+corr)/2)**2*nn[:,None]*nn[None,:]
        elif metric=='smooth_diag':
            ch=poly*np.diag(nn**2)
    fws=[]; fbs=[]
    offset=0
    for d in src:
        v=d['f1_W'].reshape(len(d['f1_W']),-1,16)
        count=v.shape[1]
        fws.append(np.einsum('ois,ik->oks',v,oldrec[offset:offset+count]).reshape(len(v),1024))
        fbs.append(d['f1_b'])
        offset+=count
    merged['f1_W']=np.concatenate(fws)
    merged['f1_b']=np.concatenate(fbs)
    merged['f2_W']=block_diag(src[0]['f2_W'],src[1]['f2_W'])
    merged['f2_b']=np.concatenate([d['f2_b'] for d in src])
    np.savez('/work/'+name+'.npz',**{k:v.astype(np.float64) for k,v in merged.items()})
    np.savez('/work/'+name+'_maps.npz',**{key:arr for i,(m,c) in enumerate(allmaps) for key,arr in [(f'map{i}',m),(f'encode{i}',c)]})
    print('  f1 allocations',list(map(len,picks)),'parameter norms',
          [(l,round(float(np.linalg.norm(merged[l+'_W'])),3)) for l in LAYERS])
    return merged



if __name__=='__main__':
    make('path_spherical',softness=None)
    make('path_sparse',softness=1.)
    make('path_centered',softness=1.,center_kernel=True)
    make('path_rational',softness=1.,center_kernel=True,rational=True)
