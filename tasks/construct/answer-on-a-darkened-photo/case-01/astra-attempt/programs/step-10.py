# WHY: Add a reusable optimizer whose entire objective consists of weight tensors and their products.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
code=r'''
import numpy as np,itertools
from scipy.optimize import minimize

def refine_coefficients(M,P0,U0,importance,J,class_strength=.35,gamma=.20,
                        support=2,iterations=40,restarts=2,seed=100,min_cos=.05):
    n,k=M.shape[0],U0.shape[0]
    w=np.asarray(importance,float)**2;w/=w.mean()
    # Temper singular values so that a single class direction cannot dominate.
    _,s,vt=np.linalg.svd(J,full_matrices=False)
    keep=s>max(s.max()*1e-8,1e-15)
    R=np.sqrt(s[keep])[:,None]*vt[keep]
    Omega=np.diag(w)+class_strength*n*(R.T@R)/max(np.sum(R*R),1e-30)
    allgroups={a:np.array(list(itertools.combinations(range(k),a)),int)
               for a in range(1,support+1)}
    def objective(flat,P,jac=True):
        U=flat.reshape(k,-1);Y=P@U;E=M-Y
        norms=np.maximum(np.linalg.norm(U,axis=1),1e-12)
        mass=P@norms
        f=np.sum(E*(Omega@E))+gamma*np.sum(w*(mass*mass-np.sum(Y*Y,axis=1)))
        if not jac:return float(f)
        g=-2*P.T@(Omega@E)
        g+=2*gamma*((P.T@(w*mass))[:,None]*U/norms[:,None]
                   -P.T@(w[:,None]*Y))
        return float(f),g.ravel()
    def update(U,P):
        G=U@U.T
        norms=np.sqrt(np.maximum(np.diag(G),1e-16))
        C=G/np.outer(norms,norms)
        tables={}
        for a,g in allgroups.items():
            ok=np.ones(len(g),bool)
            for i in range(a):
                for j in range(i+1,a):ok&=C[g[:,i],g[:,j]]>=min_cos
            g=g[ok]
            if not len(g):continue
            sub=G[g[:,:,None],g[:,None,:]]
            nn=norms[g]
            penalty=nn[:,:,None]*nn[:,None,:]-sub
            Q=sub[None]+(gamma*w/np.diag(Omega))[:,None,None,None]*penalty[None]
            Q+=1e-9*np.eye(a)[None,None]
            tables[a]=(g,np.linalg.inv(Q))
        E=M-P@U
        for sweep in range(2):
            order=range(n) if sweep==0 else range(n-1,-1,-1)
            for i in order:
                target=M[i]+(Omega[i]@E-Omega[i,i]*E[i])/Omega[i,i]
                c=U@target;bestscore=0.;bg=None;bc=None
                for a,(groups,invs) in tables.items():
                    rhs=c[groups]
                    coeff=np.einsum('gij,gj->gi',invs[i],rhs)
                    scores=np.einsum('gi,gi->g',coeff,rhs)
                    scores[np.any(coeff<=0,1)]=-np.inf
                    j=int(np.argmax(scores))
                    if scores[j]>bestscore:
                        bestscore=scores[j];bg=groups[j];bc=coeff[j]
                P[i]=0.
                if bg is not None:P[i,bg]=bc
                E[i]=M[i]-P[i]@U
        return P
    initial=objective(U0.ravel(),P0,False)
    best=(initial,P0.copy(),U0.copy(),-1,-1)
    for restart in range(restarts):
        rng=np.random.default_rng(seed+restart)
        P=P0.copy();U=U0.copy()
        if restart:U+=.015*rng.standard_normal(U.shape)*np.linalg.norm(U)/np.sqrt(U.size)
        for it in range(iterations):
            un=np.maximum(np.linalg.norm(U,axis=1),1e-12)
            U/=un[:,None];P*=un[None]
            P=update(U,P)
            value=objective(U.ravel(),P,False)
            if value<best[0]:best=(value,P.copy(),U.copy(),restart,it)
            opt=minimize(lambda x:objective(x,P),U.ravel(),jac=True,method='L-BFGS-B',
                         options={'maxiter':22,'ftol':1e-10,'gtol':1e-7})
            U=opt.x.reshape(k,-1)
        P=update(U,P)
        value=objective(U.ravel(),P,False)
        if value<best[0]:best=(value,P.copy(),U.copy(),restart,iterations)
    value,P,U,restart,it=best
    un=np.maximum(np.linalg.norm(U,axis=1),1e-12)
    U/=un[:,None];P*=un[None]
    E=M-P@U
    report=dict(objective=value,initial_objective=initial,
                relative_weight_error=float(np.sqrt(np.sum(w[:,None]*E*E)/np.sum(w[:,None]*M*M))),
                relative_class_product_error=float(np.linalg.norm(J@E)/max(np.linalg.norm(J@M),1e-15)),
                mean_support=float(np.mean((P>1e-9).sum(1))),
                restart=restart,iteration=it)
    return P,U,report

def geometry_to_conv(U,channels,h,w,length,bias_weight=1.):
    from weight_design import spatial_metric
    L=spatial_metric(h,w,length)
    ww=U[:,:-1].reshape(len(U),channels,h*w)@np.linalg.inv(L)
    return ww.reshape(len(U),channels,h,w),U[:,-1]/bias_weight
'''
open('/work/weight_refine.py','w').write(code)
print('Saved coefficient-refinement routines.')
