# WHY: Construct merged networks using only weight clustering, tensor contractions, and exact head centering.
from pathlib import Path
Path('/work/merge_weights.py').write_text(r'''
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

def cluster(w,b,g,out,k,importance=True):
    n=np.sqrt(np.maximum(np.diag(g),1e-16))
    cos=g/n[:,None]/n[None,:]
    q=np.maximum(out**2*n**2,1e-15) if importance else np.ones(len(w))
    # Sum of q_i times unit filter directions is represented in original-row coordinates.
    coeff=np.diag(q)
    mass=q.copy()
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
        mass[i]+=mass[j]
        members[i]+=members[j]
        coeff=np.delete(coeff,j,0)
        mass=np.delete(mass,j)
        members.pop(j)
        H=coeff@cos@coeff.T
    # Unit metric norm for each prototype; positive scaling is compensated downstream.
    den=np.sqrt(np.maximum(np.diag(H),1e-20))
    C=coeff/n[None,:]/den[:,None]
    nw=np.einsum('ki,i...->k...',C,w)
    nb=C@b
    rec=np.zeros((len(w),k))
    fidelity=[]
    for j,ids in enumerate(members):
        rec[ids,j]=n[ids]
        fidelity.extend((cos[np.ix_(ids,range(len(w)))]@coeff[j]/den[j]).tolist())
    print('  cluster',len(w),'->',k,'sizes',sorted(map(len,members)),
          'cos fidelity',np.round(np.quantile(fidelity,[0,.1,.5,.9,1]),3),
          'weighted distortion',round(float((2*(q.sum()-den.sum()))/q.sum()),4))
    return nw,nb,rec,C,members

def make(name,metric='smooth',importance=True,prune=True,length=1.2,poly=.5):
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
            outs.append(np.linalg.norm(np.moveaxis(v,1,0).reshape(len(w),-1),axis=1))
        w=np.concatenate(ws); b=np.concatenate(bs); out=np.concatenate(outs)
        if metric=='raw':
            ch=np.eye(w.shape[1]); sp=np.eye(np.prod(w.shape[2:]))
        elif l=='c1':
            ch=.25*np.eye(3)+.75*np.ones((3,3))
            sp=spatial(*w.shape[2:],length)
        else:
            sp=spatial(*w.shape[2:],1.0,2 if l=='c3' else 1)
        g=gram(w,b,ch,sp)
        nw,nb,oldrec,C,members=cluster(w,b,g,out,k,importance)
        merged[l+'_W']=nw; merged[l+'_b']=nb
        allmaps.append(oldrec)
        ng=C@g@C.T
        nn=np.sqrt(np.maximum(np.diag(ng),1e-16))
        corr=np.clip(ng/nn[:,None]/nn[None,:],-1,1)
        # A PSD polynomial kernel on filter directions supplies next-layer channel geometry.
        if metric=='smooth':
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
    np.savez('/work/'+name+'_maps.npz',**{f'map{i}':m for i,m in enumerate(allmaps)})
    print('  f1 allocations',list(map(len,picks)),'parameter norms',
          [(l,round(float(np.linalg.norm(merged[l+'_W'])),3)) for l in LAYERS])
    return merged

if __name__=='__main__':
    make('merge_smooth')
    make('merge_raw',metric='raw')
    make('merge_diag',metric='smooth_diag')
''')
exec(compile(Path('/work/merge_weights.py').read_text(),'/work/merge_weights.py','exec'))
