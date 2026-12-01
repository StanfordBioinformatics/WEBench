# WHY: Form positive-definite coefficient metrics from downstream weight products, without evaluating a network.
from pathlib import Path
p=Path('/work/weight_design.py')
p.write_text(p.read_text()+r'''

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
''')
import sys,numpy as np
sys.path.insert(0,'/work')
from weight_design import make_output_metrics,aggregate,fit_metric
make_output_metrics()
D=np.load('/work/operators.npz');Q=np.load('/work/output_metrics.npz')
Z=np.load('/work/channel_groups_joint.npz');widths=[16,32,48,96,96]
for l,k in enumerate(widths):
    K=aggregate(D[f'K{l}'],Z[f'labels{l-1}'],widths[l-1]) if l else D['K0']
    f=fit_metric(K,D[f'B{l}'],D[f'G{l}'],Q[f'Q{l}'],Z[f'labels{l}'],k,l==0)
    print('class-weight metric stage',l,'relative residual',f['loss']/f['energy'])
