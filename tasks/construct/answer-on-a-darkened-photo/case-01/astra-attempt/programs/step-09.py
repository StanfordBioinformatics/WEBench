# WHY: Refine the bottleneck against explicit weight-matrix objectives, not network behavior.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys,numpy as np,itertools,time,json
from scipy.optimize import minimize
sys.path.insert(0,'/work')
from weight_design import source_importance
Z=np.load('/work/source_weights.npz')
L=np.load('/work/late_weight_factors.npz')
A=np.load('/work/answer.npz')
J=np.load('/work/class_weight_directions.npy')
M=np.concatenate([L['V'],L['bias_local'][:,None]],1)
U0=np.concatenate([A['c4_w'][:,:,0,0],A['c4_b'][:,None]],1)
P0=L['P5'].copy()
n,k=M.shape[0],16
importance,_=source_importance(Z)
w=importance[5]**2
w/=w.mean()
Omega=np.diag(w)+.5*n*(J.T@J)/np.sum(J*J)
gamma=.10
allgroups={s:np.array(list(itertools.combinations(range(k),s)),int) for s in [1,2,3]}
t0=time.time()

def loss_grad_u(flat,P,grad=True):
    U=flat.reshape(k,-1)
    Y=P@U
    E=M-Y
    norms=np.maximum(np.linalg.norm(U,axis=1),1e-12)
    mass=P@norms
    base=np.sum(E*(Omega@E))
    coherence=np.sum(w*(mass*mass-np.sum(Y*Y,axis=1)))
    loss=base+gamma*coherence
    if not grad: return float(loss)
    gu=-2*P.T@(Omega@E)
    gu+=2*gamma*((P.T@(w*mass))[:,None]*(U/norms[:,None])
                 -P.T@(w[:,None]*Y))
    return float(loss),gu.ravel()

def basis_tables(U):
    G=U@U.T
    norms=np.sqrt(np.maximum(np.diag(G),1e-16))
    C=G/np.outer(norms,norms)
    groups={}
    for s,g in allgroups.items():
        ok=np.ones(len(g),bool)
        for a in range(s):
            for b in range(a+1,s):
                ok &= C[g[:,a],g[:,b]]>=0.
        g=g[ok]
        if not len(g): continue
        sub=G[g[:,:,None],g[:,None,:]]
        nn=norms[g]
        penalty=nn[:,:,None]*nn[:,None,:]-sub
        Q=sub[None,:,:,:]+(gamma*w/np.diag(Omega))[:,None,None,None]*penalty[None,:,:,:]
        Q+=1e-9*np.eye(s)[None,None,:,:]
        groups[s]=(g,np.linalg.inv(Q))
    return groups

def update_p(U,P,passes=2):
    groups=basis_tables(U)
    E=M-P@U
    for sweep in range(passes):
        order=range(n) if sweep%2==0 else range(n-1,-1,-1)
        for i in order:
            target=M[i]+(Omega[i]@E-Omega[i,i]*E[i])/Omega[i,i]
            c=U@target
            best_score=0.; best_group=None; best_coeff=None
            for s,(g,inv) in groups.items():
                rhs=c[g]
                coeff=np.einsum('gij,gj->gi',inv[i],rhs)
                score=np.einsum('gi,gi->g',coeff,rhs)
                score[np.any(coeff<=0,axis=1)]=-np.inf
                j=int(np.argmax(score))
                if score[j]>best_score:
                    best_score=score[j];best_group=g[j];best_coeff=coeff[j]
            P[i]=0.
            if best_group is not None: P[i,best_group]=best_coeff
            E[i]=M[i]-P[i]@U
    return P

best=None
history=[]
for restart in range(3):
    rng=np.random.default_rng(314+restart)
    P=P0.copy()
    U=U0.copy()
    if restart:
        # Weight-initialization perturbation only; these are not input samples.
        U+=.025*restart*rng.standard_normal(U.shape)*np.linalg.norm(U)/np.sqrt(U.size)
    for iteration in range(45):
        norms=np.maximum(np.linalg.norm(U,axis=1),1e-12)
        U/=norms[:,None];P*=norms[None,:]
        P=update_p(U,P,passes=2)
        result=minimize(lambda x:loss_grad_u(x,P),U.ravel(),jac=True,
                        method='L-BFGS-B',options={'maxiter':30,'ftol':1e-11,'gtol':1e-7})
        U=result.x.reshape(k,-1)
        value=loss_grad_u(U.ravel(),P,False)
        if best is None or value<best[0]:
            best=(value,P.copy(),U.copy(),restart,iteration)
        if iteration%15==0:
            history.append((restart,iteration,value))
value,P,U,restart,iteration=best
norms=np.maximum(np.linalg.norm(U,axis=1),1e-12)
U/=norms[:,None];P*=norms[None,:]
E=M-P@U
report=dict(
    objective=value,initial_objective=loss_grad_u(U0.ravel(),P0,False),
    relative_weight_error=float(np.sqrt(np.sum(w[:,None]*E*E)/np.sum(w[:,None]*M*M))),
    relative_class_product_error=float(np.linalg.norm(J@E)/np.linalg.norm(J@M)),
    cone_expansion_quantiles=np.quantile(P@np.linalg.norm(U,axis=1)/
                                         np.maximum(np.linalg.norm(P@U,axis=1),1e-12),
                                         [0,.25,.5,.75,1]).tolist(),
    mean_decoder_support=float(np.mean((P>1e-9).sum(1))),
    restart=restart,iteration=iteration)
np.savez('/work/refined_c4.npz',P=P,U=U,Omega=Omega)
open('/work/refined_c4_report.json','w').write(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
print('progress',history)
print('elapsed',time.time()-t0)
