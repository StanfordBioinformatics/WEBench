# WHY: Factor weight tensors and group their rows using a coefficient-only objective; no behavioral targets are used.
from pathlib import Path
p=Path('/work/weight_design.py')
p.write_text(p.read_text()+r'''

def group_means(K,beta,labels,k,weight):
    mass=np.bincount(labels,weights=weight,minlength=k)
    E=np.eye(k)[labels]*weight[:,None]
    means=np.einsum('ok,oihw->kihw',E,K,optimize=True)/mass[:,None,None,None]
    bm=E.T@beta/mass
    return means,bm,mass

def separable(means,G,mass):
    k,ni=means.shape[:2]
    L=np.linalg.cholesky(G)
    mats=(means.reshape(k,ni,9)@L)*np.sqrt(mass)[:,None,None]
    U,s,V=np.linalg.svd(mats.transpose(1,0,2),full_matrices=False)
    pw=(U[:,:,0]*s[:,0,None]).T/np.sqrt(mass)[:,None]
    dw=np.linalg.solve(L.T,V[:,0,:].T).T
    sign=np.where(dw.sum(axis=1)<0,-1.,1.)
    dw*=sign[:,None]; pw*=sign[None,:]
    norm=np.linalg.norm(dw,axis=1)
    dw/=norm[:,None];pw*=norm[None,:]
    khat=(pw[:,:,None]*dw[None,:,:]).reshape(k,ni,3,3)
    return khat,pw,dw

def repair_labels(labels,dist,k,weight):
    labels=labels.copy()
    counts=np.bincount(labels,minlength=k)
    for empty in np.where(counts==0)[0]:
        eligible=counts[labels]>1
        cost=dist[np.arange(len(labels)),labels]*weight
        cost[~eligible]=-np.inf
        i=np.argmax(cost)
        counts[labels[i]]-=1; labels[i]=empty; counts[empty]+=1
    return labels

def fit_fixed(K,beta,G,weight,labels,k,is_stem=False):
    means,bm,mass=group_means(K,beta,labels,k,weight)
    if is_stem: khat=means; pw=dw=None
    else:khat,pw,dw=separable(means,G,mass)
    F=metric_features(K,G,beta)
    C=metric_features(khat,G,bm)
    residual=F-C[labels]
    loss=np.sum(weight[:,None]*residual*residual)
    return dict(khat=khat,pw=pw,dw=dw,bm=bm,mass=mass,loss=loss,
                energy=np.sum(weight[:,None]*F*F))

def cluster_fit(K,beta,G,weight,k,is_stem=False,starts=24,seed=0):
    rng=np.random.default_rng(seed)
    F=metric_features(K,G,beta)
    ff=(F*F).sum(axis=1)
    best=None
    for start in range(starts):
        chosen=[int(rng.choice(len(F),p=weight/weight.sum()))]
        closest=((F-F[chosen[0]])**2).sum(axis=1)
        while len(chosen)<k:
            prob=closest*weight;prob[chosen]=0
            if prob.sum()==0:
                new=int(rng.choice(np.setdiff1d(np.arange(len(F)),chosen)))
            else:new=int(rng.choice(len(F),p=prob/prob.sum()))
            chosen.append(new)
            closest=np.minimum(closest,((F-F[new])**2).sum(axis=1))
        C=F[chosen]
        dist=np.maximum(0,ff[:,None]+(C*C).sum(axis=1)[None,:]-2*F@C.T)
        labels=repair_labels(np.argmin(dist,axis=1),dist,k,weight)
        for iteration in range(60):
            fit=fit_fixed(K,beta,G,weight,labels,k,is_stem)
            if best is None or fit['loss']<best['loss']:
                best=dict(fit);best['labels']=labels.copy()
            C=metric_features(fit['khat'],G,fit['bm'])
            dist=np.maximum(0,ff[:,None]+(C*C).sum(axis=1)[None,:]-2*F@C.T)
            new=repair_labels(np.argmin(dist,axis=1),dist,k,weight)
            if np.array_equal(new,labels):break
            labels=new
    return best

def initialize():
    D=np.load('/work/operators.npz')
    widths=[16,32,48,96,96]
    labels=None; save={}
    for l,k in enumerate(widths):
        K=aggregate(D[f'K{l}'],labels,widths[l-1]) if l else D['K0']
        f=cluster_fit(K,D[f'B{l}'],D[f'G{l}'],D[f'I{l}'],k,l==0,starts=40,seed=912+l)
        labels=f['labels']
        save[f'labels{l}']=labels
        print('stage',l,'relative coefficient loss',f['loss']/f['energy'],
              'cluster sizes',np.bincount(np.bincount(labels,minlength=k))[1:].tolist())
    np.savez('/work/channel_groups_initial.npz',**save)

def export(groups_file,outfile,renormalize=True):
    D=np.load('/work/operators.npz');W=np.load('/work/source_weights.npz')
    groups=np.load(groups_file)
    widths=[16,32,48,96,96];out={};prev=None
    for l,k in enumerate(widths):
        K=aggregate(D[f'K{l}'],prev,widths[l-1]) if l else D['K0']
        labels=groups[f'labels{l}']
        f=fit_fixed(K,D[f'B{l}'],D[f'G{l}'],D[f'I{l}'],labels,k,l==0)
        X=metric_features(K,D[f'G{l}'])
        Y=metric_features(f['khat'],D[f'G{l}'])
        target=np.bincount(labels,weights=D[f'I{l}']*(X*X).sum(axis=1),minlength=k)/f['mass']
        gain=np.sqrt(target/np.maximum((Y*Y).sum(axis=1),1e-16))
        gain=np.clip(gain,1.,1.8) if renormalize else np.ones(k)
        khat=f['khat']*gain[:,None,None,None]
        bm=f['bm']*gain
        if l==0:
            out['stem_w']=khat
            out['stem_b']=bm-boundary_dc(khat,32)@D['rgb']
        else:
            block=l
            out[f'dw{block}_w']=f['dw'].reshape(widths[l-1],1,3,3)
            out[f'dw{block}_b']=np.zeros(widths[l-1])
            out[f'pw{block}_w']=(f['pw']*gain[:,None])[:,:,None,None]
            n=[None,32,16,16,8][l]
            stride=[None,2,1,2,1][l]
            out[f'pw{block}_b']=bm-boundary_dc(khat,n,stride).sum(axis=1)
        print('export stage',l,'gain quantiles',np.round(np.quantile(gain,[0,.5,1]),4),
              'tensor relative loss',f['loss']/f['energy'])
        prev=labels
    out['dw5_w']=np.zeros((96,1,3,3));out['dw5_w'][:,:,1:,1:]=.25
    out['dw5_b']=np.zeros(96)
    out['pw5_w']=(D['H']@np.eye(96)[prev])[:,:,None,None]
    out['pw5_b']=W['fc1_b'].copy()
    out['fc_w']=W['fc2_w'].copy();out['fc_b']=W['fc2_b'].copy()
    out={k:np.asarray(v,dtype=np.float64) for k,v in out.items()}
    assert sum(v.size for v in out.values())==33436
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(outfile,**out)
    print('saved',outfile,'arrays',len(out),'numbers',sum(v.size for v in out.values()))
''')
import sys
sys.path.insert(0,'/work')
from weight_design import initialize,export
initialize()
export('/work/channel_groups_initial.npz','/work/answer.npz')
