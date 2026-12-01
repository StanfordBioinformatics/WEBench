
import numpy as np

def corr(x,y,ell=1.25,nugget=.15):
    x=np.asarray(x); y=np.asarray(y)
    return np.exp(-((x[:,None]-y[None,:])/ell)**2/2)+nugget*(x[:,None]==y[None,:])

def projection(src,ell=1.25,pooled=False):
    src=np.asarray(src)
    if pooled:
        dst=np.arange(-2,4)
        Q=np.zeros((6,3))
        for j in range(3):Q[2*j:2*j+2,j]=.5
    else:
        dst=np.arange(-1,2); Q=np.eye(3)
    G=Q.T@corr(dst,dst,ell)@Q
    H=Q.T@corr(dst,src,ell)
    P=np.linalg.solve(G,H)
    v=np.linalg.solve(G,np.ones(3)); v/=v.sum()
    P+=v[:,None]*(1-P.sum(axis=0))[None,:]
    return P,G

def project2(K,ys,xs,ell=1.25,pooled=False):
    Py,Gy=projection(ys,ell,pooled)
    Px,Gx=projection(xs,ell,pooled)
    B=np.einsum('ah,oihw,bw->oiab',Py,K,Px,optimize=True)
    G=np.kron(Gy,Gx)
    G/=np.diag(G).mean()
    return B,G

def boundary_dc(a,n,s=1,d=1):
    kh,kw=a.shape[-2:]; p=np.arange((n+s-1)//s)*s
    fy=np.array([np.mean((p+(i-kh//2)*d>=0)&(p+(i-kh//2)*d<n)) for i in range(kh)])
    fx=np.array([np.mean((p+(i-kw//2)*d>=0)&(p+(i-kw//2)*d<n)) for i in range(kw)])
    return np.einsum('oihw,h,w->oi',a,fy,fx)

def full_residual(W):
    R=np.zeros((96,96,3,3))
    for g in range(4):
        R[g*24:(g+1)*24,g*24:(g+1)*24]=W['conv4_w'][g*24:(g+1)*24]
    R[np.arange(96),np.arange(96),1,1]+=1
    return R

def aggregate(K,labels,k):
    if labels is None:return K.copy()
    E=np.eye(k)[labels]
    return np.einsum('oihw,ij->ojhw',K,E,optimize=True)

def metric_features(K,G,beta=None):
    L=np.linalg.cholesky(G)
    F=(K.reshape(K.shape[0],K.shape[1],9)@L).reshape(K.shape[0],-1)
    if beta is not None:F=np.column_stack([F,beta])
    return F

def make_operators():
    W=np.load('/work/source_weights.npz')
    C=np.load('/work/design_centers.npz')
    c=[C['rgb'],C['c1'],C['c2'],C['c3'],C['c5'],C['c6']]
    K=[]; G=[]; B=[]
    A,M=project2(W['conv1_w'],np.arange(-1,2),np.arange(-2,3),pooled=True)
    K.append(A/c[1][:,None,None,None]); G.append(M)
    B.append((boundary_dc(W['conv1_w'],64,2)@c[0]+W['conv1_b'])/c[1])
    A,M=project2(W['conv2_w'],np.arange(-2,3),np.arange(-1,2))
    K.append(A*c[1][None,:,None,None]/c[2][:,None,None,None]); G.append(M)
    B.append((boundary_dc(W['conv2_w'],32,2)@c[1]+W['conv2_b'])/c[2])
    A,M=project2(W['conv3_w'],np.arange(-1,2)*2,np.arange(-1,2)*2)
    # Fixed positive-homogeneous scaling for the omitted 2x2 max pool.
    K.append(2*A*c[2][None,:,None,None]/c[3][:,None,None,None]); G.append(M)
    B.append(2*(boundary_dc(W['conv3_w'],16,1,2)@c[2]+W['conv3_b'])/c[3])
    R=full_residual(W)*C['residual_gate'][:,None,None,None]
    F=np.zeros((128,96,3,9))
    for t in range(7):
        F[:,:,:,t:t+3]+=np.einsum('oj,jihw->oihw',W['conv5_w'][:,:,0,t],R,optimize=True)
    # Algebraic composition with average pooling: a 6x18 coefficient tensor.
    F=np.repeat(np.repeat(F,2,axis=2),2,axis=3)/4
    A,M=project2(F,np.arange(-2,4),np.arange(-8,10),ell=1.5)
    K.append(A*c[3][None,:,None,None]/c[4][:,None,None,None]); G.append(M)
    B.append((boundary_dc(W['conv5_w'],8)@C['c4']+W['conv5_b'])/c[4])
    A,M=project2(W['conv6_w'],np.arange(-3,4),[0])
    K.append(A*c[4][None,:,None,None]/c[5][:,None,None,None]); G.append(M)
    B.append((boundary_dc(W['conv6_w'],8)@c[4]+W['conv6_b'])/c[5])
    H=W['fc1_w']*c[5][None,:]
    f2=W['fc2_w']-W['fc2_w'].mean(axis=0,keepdims=True)
    imp=[None]*5
    imp[4]=((f2*f2).sum(axis=0)[:,None]*H*H).sum(axis=0)
    imp[4]/=imp[4].mean()
    for l in range(3,-1,-1):
        a=K[l+1].reshape(K[l+1].shape[0],K[l+1].shape[1],9)
        en=np.einsum('ois,st,oit->oi',a,G[l+1],a,optimize=True)
        imp[l]=np.einsum('o,oi->i',imp[l+1],en)
        imp[l]/=imp[l].mean()
    out={'H':H,'rgb':c[0]}
    for l in range(5):
        out[f'K{l}']=K[l];out[f'G{l}']=G[l];out[f'B{l}']=B[l]
        out[f'I{l}']=np.clip(imp[l],.05,20)
    np.savez('/work/operators.npz',**out)
    for l in range(5):
        print('operator',l,K[l].shape,'coefficient norm',np.linalg.norm(K[l]),
              'centering residual norm',np.linalg.norm(B[l]),
              'importance range', (imp[l].min(),imp[l].max()))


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


def joint_refine(infile,outfile,sweeps=80,seed=643):
    D=np.load('/work/operators.npz');Z=np.load(infile)
    widths=[16,32,48,96,96]
    labels=[Z[f'labels{l}'].copy() for l in range(5)]
    weights=[D[f'I{l}'] for l in range(5)]
    T=[];den=[]
    for l in range(5):
        a=D[f'K{l}'];L=np.linalg.cholesky(D[f'G{l}'])
        T.append(a.reshape(a.shape[0],a.shape[1],9)@L)
        den.append(np.sum(weights[l][:,None,None]*T[l]**2)
                   +np.sum(weights[l]*D[f'B{l}']**2))
    rng=np.random.default_rng(seed)
    history=[]
    def refit():
        fits=[];targets=[];res=[];bres=[]
        total=0
        for l,k in enumerate(widths):
            K=aggregate(D[f'K{l}'],labels[l-1],widths[l-1]) if l else D['K0']
            f=fit_fixed(K,D[f'B{l}'],D[f'G{l}'],weights[l],labels[l],k,l==0)
            L=np.linalg.cholesky(D[f'G{l}'])
            z=f['khat'].reshape(k,K.shape[1],9)@L
            a=K.reshape(K.shape[0],K.shape[1],9)@L
            fits.append(f);targets.append(z)
            res.append(a-z[labels[l]])
            bres.append(D[f'B{l}']-f['bm'][labels[l]])
            total+=f['loss']/den[l]
        return fits,targets,res,bres,total
    fits,targets,R,Rb,total=refit()
    print('joint initial objective',total)
    for sweep in range(sweeps):
        moves=0
        for l in rng.permutation(5):
            k=widths[l]
            counts=np.bincount(labels[l],minlength=k)
            target=targets[l].reshape(k,-1)
            for i in rng.permutation(len(labels[l])):
                old=labels[l][i]
                if counts[old]<=1:continue
                diff=target[old][None,:]-target
                delta=(2*diff@R[l][i].reshape(-1)+(diff*diff).sum(axis=1))
                db=fits[l]['bm'][old]-fits[l]['bm']
                delta+=(2*db*Rb[l][i]+db*db)
                delta*=weights[l][i]/den[l]
                if l<4:
                    column=T[l+1][:,i,:]
                    inner=np.einsum('os,ojs,o->j',column,R[l+1],weights[l+1],optimize=True)
                    norm=np.einsum('os,os,o->',column,column,weights[l+1])
                    dn=2*(inner-inner[old])+2*norm
                    dn[old]=0
                    delta+=dn/den[l+1]
                new=int(np.argmin(delta))
                if new==old or delta[new]>=-1e-12:continue
                R[l][i]+=targets[l][old]-targets[l][new]
                Rb[l][i]+=fits[l]['bm'][old]-fits[l]['bm'][new]
                if l<4:
                    R[l+1][:,old,:]-=T[l+1][:,i,:]
                    R[l+1][:,new,:]+=T[l+1][:,i,:]
                labels[l][i]=new
                counts[old]-=1;counts[new]+=1;moves+=1
        fits,targets,R,Rb,newtotal=refit()
        assert newtotal<=total+1e-8,(newtotal,total)
        total=newtotal;history.append(total)
        if sweep%5==0 or moves==0:print('sweep',sweep,'moves',moves,'objective',total)
        if moves==0:break
    np.savez(outfile,**{f'labels{l}':labels[l] for l in range(5)})
    for l in range(5):
        print('stage',l,'relative coefficient loss',fits[l]['loss']/fits[l]['energy'])
    return total


def make_output_metrics():
    D=np.load('/work/operators.npz');W=np.load('/work/source_weights.npz')
    f2=W['fc2_w']-W['fc2_w'].mean(axis=0,keepdims=True)
    Q=f2.T@f2
    Q=.5*(Q+np.diag(np.diag(Q)))
    Q=D['H'].T@Q@D['H']
    out={}
    for l in range(4,-1,-1):
        Q=.5*(Q+np.diag(np.diag(Q)))
        Q/=np.trace(Q)/len(Q)
        out[f'Q{l}']=Q
        vals=np.linalg.eigvalsh(Q)
        print('metric',l,'eigenvalue range',vals[[0,-1]],
              'diagonal range',np.diag(Q)[[np.argmin(np.diag(Q)),np.argmax(np.diag(Q))]])
        if l:
            K=D[f'K{l}'].reshape(D[f'K{l}'].shape[0],D[f'K{l}'].shape[1],9)
            R=np.linalg.cholesky(Q).T
            L=np.linalg.cholesky(D[f'G{l}'])
            X=np.einsum('ao,ois,st->ait',R,K,L,optimize=True)
            X=X.transpose(0,2,1).reshape(-1,K.shape[1])
            Q=X.T@X
    np.savez('/work/output_metrics.npz',**out)

def fit_metric(K,beta,G,Q,labels,k,is_stem=False):
    E=np.eye(k)[labels]
    J=E.T@Q@E
    T=np.linalg.solve(J,E.T@Q)
    means=np.einsum('ko,oihw->kihw',T,K,optimize=True)
    bm=T@beta
    if is_stem:
        khat=means;pw=dw=None
    else:
        ni=K.shape[1]
        R=np.linalg.cholesky(J).T;L=np.linalg.cholesky(G)
        Y=np.einsum('ak,kis,st->ait',R,means.reshape(k,ni,9),L,optimize=True)
        U,s,V=np.linalg.svd(Y.transpose(1,0,2),full_matrices=False)
        pw=np.linalg.solve(R,(U[:,:,0]*s[:,0,None]).T)
        dw=np.linalg.solve(L.T,V[:,0,:].T).T
        signs=np.where(dw.sum(axis=1)<0,-1.,1.)
        dw*=signs[:,None];pw*=signs[None,:]
        norm=np.linalg.norm(dw,axis=1)
        dw/=norm[:,None];pw*=norm[None,:]
        khat=(pw[:,:,None]*dw[None,:,:]).reshape(k,ni,3,3)
    F=metric_features(K,G,beta);C=metric_features(khat,G,bm)
    Z=F-C[labels]
    loss=np.sum(Z*(Q@Z))
    energy=np.sum(F*(Q@F))
    return dict(khat=khat,pw=pw,dw=dw,bm=bm,loss=loss,energy=energy,
                mass=np.bincount(labels,weights=np.diag(Q),minlength=k))


def project_rows(X,radii):
    return X*(radii/np.maximum(np.linalg.norm(X,axis=1),1e-30))[:,None]

def sphere_quadratic(B,J,radii,X=None,steps=300):
    if X is None:X=project_rows(B,radii)
    rate=1/np.linalg.eigvalsh(J)[-1]
    for iteration in range(steps):
        Y=project_rows(X-rate*(J@(X-B)),radii)
        change=np.linalg.norm(Y-X)
        X=Y
        if change<1e-9*(1+np.linalg.norm(X)):break
    return X

def fit_energy_metric(K,beta,G,Q,labels,k,is_stem=False,rounds=30,source_energy=None):
    f=fit_metric(K,beta,G,Q,labels,k,is_stem)
    E=np.eye(k)[labels];J=E.T@Q@E
    M=np.einsum('ko,oihw->kihw',np.linalg.solve(J,E.T@Q),K,optimize=True)
    ni=K.shape[1];L=np.linalg.cholesky(G)
    source=metric_features(K,G)
    row_energy=(source*source).sum(axis=1) if source_energy is None else source_energy
    target=np.bincount(labels,weights=np.diag(Q)*row_energy,minlength=k)
    target/=np.bincount(labels,weights=np.diag(Q),minlength=k)
    base=np.linalg.norm(metric_features(f['khat'],G),axis=1)
    limits=(.7,1.8) if source_energy is None else (.5,2.2)
    gain=np.clip(np.sqrt(target)/np.maximum(base,1e-30),*limits)
    radii=base*gain
    if is_stem:
        B=metric_features(M,G)
        X=sphere_quadratic(B,J,radii,steps=1000)
        khat=np.linalg.solve(L.T,X.reshape(k,ni,9).reshape(-1,9).T).T.reshape(k,ni,3,3)
        pw=dw=None
    else:
        M=M.reshape(k,ni,9)
        dw=f['dw'].copy()
        dn=np.sqrt(np.einsum('is,st,it->i',dw,G,dw))
        dw/=dn[:,None]
        pw=project_rows(f['pw']*dn[None,:],radii)
        previous=np.inf
        for it in range(rounds):
            v=np.einsum('kis,ka,ai->is',M,J,pw,optimize=True)
            dw=v/np.maximum(np.sqrt(np.einsum('is,st,it->i',v,G,v)),1e-30)[:,None]
            B=np.einsum('kis,st,it->ki',M,G,dw,optimize=True)
            pw=sphere_quadratic(B,J,radii,X=pw,steps=300)
            khat=pw[:,:,None]*dw[None,:,:]
            R=K.reshape(K.shape[0],ni,9)-khat[labels]
            value=np.einsum('ois,op,pit,st->',R,Q,R,G,optimize=True)
            if abs(previous-value)<1e-9*(1+value):break
            previous=value
        khat=khat.reshape(k,ni,3,3)
    residual=metric_features(K,G,beta)-metric_features(khat,G,f['bm'])[labels]
    f.update(khat=khat,pw=pw,dw=dw,loss=np.sum(residual*(Q@residual)),gain=gain)
    return f

def export_metric(groups_file,outfile,original_energy=False):
    D=np.load('/work/operators.npz');W=np.load('/work/source_weights.npz')
    Q=np.load('/work/output_metrics.npz');groups=np.load(groups_file)
    U=np.load('/work/unprojected_operators.npz') if original_energy else None
    widths=[16,32,48,96,96];out={};prev=None
    for l,k in enumerate(widths):
        K=aggregate(D[f'K{l}'],prev,widths[l-1]) if l else D['K0']
        labels=groups[f'labels{l}']
        energy=None
        if U is not None:
            A=aggregate(U[f'K{l}'],prev,widths[l-1]) if l else U['K0']
            A=A.reshape(A.shape[0],A.shape[1],-1)
            energy=np.einsum('ois,st,oit->o',A,U[f'G{l}'],A,optimize=True)
        f=fit_energy_metric(K,D[f'B{l}'],D[f'G{l}'],Q[f'Q{l}'],labels,k,l==0,source_energy=energy)
        if l==0:
            out['stem_w']=f['khat']
            out['stem_b']=f['bm']-boundary_dc(f['khat'],32)@D['rgb']
        else:
            out[f'dw{l}_w']=f['dw'].reshape(widths[l-1],1,3,3)
            out[f'dw{l}_b']=np.zeros(widths[l-1])
            out[f'pw{l}_w']=f['pw'][:,:,None,None]
            out[f'pw{l}_b']=f['bm']-boundary_dc(f['khat'],[0,32,16,16,8][l],
                                                              [0,2,1,2,1][l]).sum(axis=1)
        print('energy-constrained stage',l,'relative metric error',f['loss']/f['energy'],
              'norm target ratios',np.round(np.quantile(f['gain'],[0,.5,1]),4))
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
    print('saved',outfile,'largest coefficient',max(np.abs(v).max() for v in out.values()))


def refine_metric_groups(infile,outfile,rounds=5,proposals=180,seed=817):
    D=np.load('/work/operators.npz');Qs=np.load('/work/output_metrics.npz');Z=np.load(infile)
    widths=[16,32,48,96,96]
    labels=[Z[f'labels{l}'].copy() for l in range(5)]
    Ks=[];fits=[];den=[]
    for l,k in enumerate(widths):
        K=aggregate(D[f'K{l}'],labels[l-1],widths[l-1]) if l else D['K0']
        Ks.append(K)
        fits.append(fit_metric(K,D[f'B{l}'],D[f'G{l}'],Qs[f'Q{l}'],labels[l],k,l==0))
        F=metric_features(D[f'K{l}'],D[f'G{l}'],D[f'B{l}'])
        den.append(np.sum(F*(Qs[f'Q{l}']@F)))
    objective=lambda:sum(fits[l]['loss']/den[l] for l in range(5))
    print('metric grouping initial objective',objective())
    rng=np.random.default_rng(seed)
    accepted=0
    for rd in range(rounds):
        changes=0
        for l in rng.permutation(5):
            k=widths[l];F=metric_features(Ks[l],D[f'G{l}'],D[f'B{l}'])
            ff=(F*F).sum(axis=1)
            for iteration in range(proposals):
                z=labels[l].copy();counts=np.bincount(z,minlength=k)
                i=int(rng.integers(len(z)));old=z[i]
                C=metric_features(fits[l]['khat'],D[f'G{l}'],fits[l]['bm'])
                dist=((C-F[i])**2).sum(axis=1)
                near=np.argsort(dist)
                near=near[near!=old][:min(10,k-1)]
                destination=int(rng.choice(near)) if rng.random()<.9 else int(rng.integers(k))
                if destination==old:continue
                if counts[old]>1 and rng.random()<.75:
                    z[i]=destination
                else:
                    members=np.where(z==destination)[0]
                    if counts[old]==1 and len(members)==1:
                        multi=np.where(counts[z]>1)[0]
                        if len(multi)==0:continue
                        ds=((F[multi]-F[i])**2).sum(axis=1)
                        members=multi[np.argsort(ds)[:min(10,len(multi))]]
                    j=int(rng.choice(members))
                    if z[i]==z[j]:continue
                    z[i],z[j]=z[j],z[i]
                candidate=fit_metric(Ks[l],D[f'B{l}'],D[f'G{l}'],Qs[f'Q{l}'],z,k,l==0)
                change=(candidate['loss']-fits[l]['loss'])/den[l]
                if l<4:
                    Kn=aggregate(D[f'K{l+1}'],z,k)
                    fn=fit_metric(Kn,D[f'B{l+1}'],D[f'G{l+1}'],Qs[f'Q{l+1}'],
                                  labels[l+1],widths[l+1],False)
                    change+=(fn['loss']-fits[l+1]['loss'])/den[l+1]
                if change < -1e-10:
                    labels[l]=z;fits[l]=candidate
                    if l<4:Ks[l+1]=Kn;fits[l+1]=fn
                    changes+=1;accepted+=1
        print('round',rd,'accepted',changes,'objective',objective())
        if not changes:break
    np.savez(outfile,**{f'labels{l}':labels[l] for l in range(5)})
    for l in range(5):print('stage',l,'metric residual',fits[l]['loss']/fits[l]['energy'])
    print('total accepted tensor-objective changes',accepted)


def safe_initialize(outfile):
    D=np.load('/work/operators.npz');Q=np.load('/work/output_metrics.npz')
    widths=[16,32,48,96,96]
    labels=None;save={};geometry={}
    for l,k in enumerate(widths):
        K=aggregate(D[f'K{l}'],labels,widths[l-1]) if l else D['K0']
        F=metric_features(K,D[f'G{l}'],D[f'B{l}'])
        U=metric_features(D[f'K{l}'],D[f'G{l}'])
        U/=np.linalg.norm(U,axis=1)[:,None]
        cosine=U@U.T
        threshold=.15 if l<3 else .35
        weight=.5*(D[f'I{l}']+np.diag(Q[f'Q{l}']))
        groups=[np.array([i]) for i in range(len(K))]
        centers=F.copy();mass=weight.copy();compat=cosine.copy()
        while len(groups)>k:
            dist=np.maximum(0,(centers*centers).sum(axis=1)[:,None]+
                             (centers*centers).sum(axis=1)[None,:]-2*centers@centers.T)
            cost=dist*(mass[:,None]*mass[None,:])/(mass[:,None]+mass[None,:])
            valid=(compat>=threshold)&np.triu(np.ones(cost.shape,dtype=bool),1)
            cost[~valid]=np.inf
            if not np.isfinite(cost).any():
                threshold-=.05
                if threshold < -1e-8:raise RuntimeError('No nonopposing grouping found')
                continue
            a,b=np.unravel_index(np.argmin(cost),cost.shape)
            centers[a]=(mass[a]*centers[a]+mass[b]*centers[b])/(mass[a]+mass[b])
            mass[a]+=mass[b];groups[a]=np.r_[groups[a],groups[b]]
            compat[a]=np.minimum(compat[a],compat[b]);compat[:,a]=compat[a]
            compat[a,a]=1
            keep=np.arange(len(groups))!=b
            groups=[g for j,g in enumerate(groups) if j!=b]
            centers=centers[keep];mass=mass[keep];compat=compat[keep][:,keep]
        labels=np.empty(len(K),dtype=int)
        for j,g in enumerate(groups):labels[g]=j
        save[f'labels{l}']=labels.copy()
        geometry[f'C{l}']=cosine;geometry[f'threshold{l}']=threshold
        mask=(labels[:,None]==labels[None,:])&np.triu(np.ones(cosine.shape,dtype=bool),1)
        f=fit_metric(K,D[f'B{l}'],D[f'G{l}'],Q[f'Q{l}'],labels,k,l==0)
        print('safe stage',l,'threshold',threshold,'min grouped cosine',cosine[mask].min(),
              'metric residual',f['loss']/f['energy'])
    np.savez(outfile,**save)
    np.savez('/work/group_geometry.npz',**geometry)

def refine_safe_groups(infile,outfile,rounds=5,proposals=180,seed=817):
    D=np.load('/work/operators.npz');Qs=np.load('/work/output_metrics.npz');Z=np.load(infile)
    widths=[16,32,48,96,96]
    geometry=np.load('/work/group_geometry.npz')
    labels=[Z[f'labels{l}'].copy() for l in range(5)]
    Ks=[];fits=[];den=[]
    for l,k in enumerate(widths):
        K=aggregate(D[f'K{l}'],labels[l-1],widths[l-1]) if l else D['K0']
        Ks.append(K)
        fits.append(fit_metric(K,D[f'B{l}'],D[f'G{l}'],Qs[f'Q{l}'],labels[l],k,l==0))
        F=metric_features(D[f'K{l}'],D[f'G{l}'],D[f'B{l}'])
        den.append(np.sum(F*(Qs[f'Q{l}']@F)))
    objective=lambda:sum(fits[l]['loss']/den[l] for l in range(5))
    print('metric grouping initial objective',objective())
    rng=np.random.default_rng(seed)
    accepted=0
    for rd in range(rounds):
        changes=0
        for l in rng.permutation(5):
            k=widths[l];F=metric_features(Ks[l],D[f'G{l}'],D[f'B{l}'])
            ff=(F*F).sum(axis=1)
            for iteration in range(proposals):
                z=labels[l].copy();counts=np.bincount(z,minlength=k)
                i=int(rng.integers(len(z)));old=z[i]
                C=metric_features(fits[l]['khat'],D[f'G{l}'],fits[l]['bm'])
                dist=((C-F[i])**2).sum(axis=1)
                near=np.argsort(dist)
                near=near[near!=old][:min(10,k-1)]
                destination=int(rng.choice(near)) if rng.random()<.9 else int(rng.integers(k))
                if destination==old:continue
                if counts[old]>1 and rng.random()<.75:
                    z[i]=destination
                else:
                    members=np.where(z==destination)[0]
                    if counts[old]==1 and len(members)==1:
                        multi=np.where(counts[z]>1)[0]
                        if len(multi)==0:continue
                        ds=((F[multi]-F[i])**2).sum(axis=1)
                        members=multi[np.argsort(ds)[:min(10,len(multi))]]
                    j=int(rng.choice(members))
                    if z[i]==z[j]:continue
                    z[i],z[j]=z[j],z[i]
                same=(z[:,None]==z[None,:])
                if np.any(geometry[f'C{l}'][same] < float(geometry[f'threshold{l}'])-1e-10):continue
                candidate=fit_metric(Ks[l],D[f'B{l}'],D[f'G{l}'],Qs[f'Q{l}'],z,k,l==0)
                change=(candidate['loss']-fits[l]['loss'])/den[l]
                if l<4:
                    Kn=aggregate(D[f'K{l+1}'],z,k)
                    fn=fit_metric(Kn,D[f'B{l+1}'],D[f'G{l+1}'],Qs[f'Q{l+1}'],
                                  labels[l+1],widths[l+1],False)
                    change+=(fn['loss']-fits[l+1]['loss'])/den[l+1]
                if change < -1e-10:
                    labels[l]=z;fits[l]=candidate
                    if l<4:Ks[l+1]=Kn;fits[l+1]=fn
                    changes+=1;accepted+=1
        print('round',rd,'accepted',changes,'objective',objective())
        if not changes:break
    np.savez(outfile,**{f'labels{l}':labels[l] for l in range(5)})
    for l in range(5):print('stage',l,'metric residual',fits[l]['loss']/fits[l]['energy'])
    print('total accepted tensor-objective changes',accepted)

