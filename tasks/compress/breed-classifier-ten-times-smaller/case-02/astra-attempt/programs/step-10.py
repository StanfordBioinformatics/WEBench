# WHY: Optimize separable weight factors under coefficient-energy constraints, using only weight-derived matrices.
from pathlib import Path
p=Path('/work/weight_design.py')
p.write_text(p.read_text()+r'''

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

def fit_energy_metric(K,beta,G,Q,labels,k,is_stem=False,rounds=30):
    f=fit_metric(K,beta,G,Q,labels,k,is_stem)
    E=np.eye(k)[labels];J=E.T@Q@E
    M=np.einsum('ko,oihw->kihw',np.linalg.solve(J,E.T@Q),K,optimize=True)
    ni=K.shape[1];L=np.linalg.cholesky(G)
    source=metric_features(K,G)
    target=np.bincount(labels,weights=np.diag(Q)*(source*source).sum(axis=1),minlength=k)
    target/=np.bincount(labels,weights=np.diag(Q),minlength=k)
    base=np.linalg.norm(metric_features(f['khat'],G),axis=1)
    gain=np.clip(np.sqrt(target)/np.maximum(base,1e-30),.7,1.8)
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

def export_metric(groups_file,outfile):
    D=np.load('/work/operators.npz');W=np.load('/work/source_weights.npz')
    Q=np.load('/work/output_metrics.npz');groups=np.load(groups_file)
    widths=[16,32,48,96,96];out={};prev=None
    for l,k in enumerate(widths):
        K=aggregate(D[f'K{l}'],prev,widths[l-1]) if l else D['K0']
        labels=groups[f'labels{l}']
        f=fit_energy_metric(K,D[f'B{l}'],D[f'G{l}'],Q[f'Q{l}'],labels,k,l==0)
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
''')
import sys,shutil
sys.path.insert(0,'/work')
from weight_design import export_metric
shutil.copyfile('/work/answer.npz','/work/diagonal_metric_candidate.npz')
export_metric('/work/channel_groups_joint.npz','/work/answer.npz')
