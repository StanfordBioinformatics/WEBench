
import numpy as np
import scipy.linalg as la
from scipy.spatial.distance import cdist
from scipy.optimize import nnls,minimize
z=np.load('/work/source_weights.npz')
A,B,C,D=[z[k] for k in ['W1','W2','W3','W4']]
a,b,c,d=[z[k] for k in ['b1','b2','b3','b4']]
lost=z['lost_units'].astype(int)
keep=np.setdiff1d(np.arange(16),lost)
Q=np.load('/work/extended_features.npz')['Q']
Fc=np.column_stack([D.T,3*c,np.ones(320)])
U,s,_=la.svd(Fc,full_matrices=False)
V=U@((s*s/(s*s+10))[:,None]*(U.T@C))
F=np.column_stack([C.T@c,C.sum(0),np.linalg.norm(C,axis=0),
 C.T@(D.T@d),C.T@(c*c),C.T@abs(c),np.sum(abs(C),0),np.max(C,0),np.min(C,0)])
ks=np.load('/work/incoming_kernels.npz')
def signature(tr,targets,mode='mix',bs=1,bw=16):
    CV=.5*(C+V) if mode=='mix' else V
    sx=CV[:,tr].std(0);sy=B[tr].std(1)
    X=np.column_stack([(CV[:,tr]-CV[:,tr].mean(0))/sx,bs*(c-c.mean())/c.std()])
    Y=np.column_stack([(B[tr].T-B[tr].mean(1))/sy,bs*(a-a.mean())/a.std()])
    dist=cdist(X,X,'sqeuclidean')
    width=bw*np.median(dist[np.triu_indices(320,1)])
    K=np.exp(-dist/width);Kq=np.exp(-cdist(Y,X,'sqeuclidean')/width)
    out=Kq@la.solve(K+np.eye(320),CV[:,targets]-CV[:,targets].mean(0),assume_a='pos')
    return (np.median(sy/sx)*out+B[tr].mean()).T
def gram(tr,targets,kname,ridge):
    H=(V-V.mean(0)).T@(V-V.mean(0))
    Bt=B[tr]-B[tr].mean(1)[:,None]
    G=Bt@Bt.T;ii=np.triu_indices(len(tr),1)
    co=np.linalg.lstsq(np.column_stack([H[np.ix_(tr,tr)][ii],np.ones(len(ii[0]))]),G[ii],rcond=None)[0]
    g=co[0]*H[np.ix_(targets,tr)]+co[1]
    q=a-a.mean();q/=np.linalg.norm(q)
    outbias=C.T@(c-c.mean())
    co=np.linalg.lstsq(np.column_stack([outbias[tr],np.ones(len(tr))]),Bt@q,rcond=None)[0]
    g=np.column_stack([g,co[0]*outbias[targets]+co[1]])
    M=np.vstack([Bt,q]);MK=M@ks[kname]
    return la.solve(MK@M.T+ridge*np.eye(len(M)),g.T,assume_a='pos').T@MK+B[tr].mean()
def normcorrect(tr,targets):
    P=signature(tr,targets)
    X=np.column_stack([np.ones(320),np.sum(A[:,:48]**2,1),np.sum(A[:,48:]**2,1),a*a])
    y=np.sum(B[tr]**2,0)
    total=X@np.linalg.lstsq(X,y,rcond=None)[0]*16/len(tr)
    energy=np.maximum(total-y,0)
    m=16-len(tr);var=np.mean(B[tr]**2)
    factor=np.clip((energy+4*m*var)/(5*m*var),.25,3)
    return P*factor
def joint(tr,targets):
    P=signature(tr,targets);Bt=B[tr]
    names=['linear_b0_m0','linear_b3_m0','poly4_b1_m0','rbf_b3_m0','summary_b4_m0','summary_b16_m0']
    kernels=[ks[k] for k in names]+[np.ones((320,320))]
    ix=np.triu_indices(320,1)
    design=np.column_stack([K[ix] for K in kernels])
    co=nnls(design,(Bt.T@Bt)[ix])[0]
    K=sum(t*K for t,K in zip(co,kernels))*16/len(tr)
    CV=.5*(C+V);H=(CV-CV.mean(0)).T@(CV-CV.mean(0))
    ii=np.triu_indices(len(tr),1);G=Bt@Bt.T
    co=np.linalg.lstsq(np.column_stack([H[np.ix_(tr,tr)][ii],np.ones(len(ii[0]))]),G[ii],rcond=None)[0]
    HG=co[0]*H+co[1]
    mask=np.ones((16,16));mask[np.ix_(tr,tr)]=0;np.fill_diagonal(mask,0)
    def fun(flat):
        M=B.copy();M[targets]=flat.reshape(len(targets),320)
        GG=M@M.T;E=(GG-HG)*mask;R=M[targets]-P
        val=np.sum(E*E)+np.sum(R*R)+.1*(np.sum(GG*GG)-2*np.sum((M@K)*M))
        grad=4*E@M+.4*(GG@M-M@K)
        return val,(grad[targets]+2*R).ravel()
    opt=minimize(fun,P.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':120,'ftol':1e-9})
    return opt.x.reshape(len(targets),320)
def descriptor(tr,targets,y,cols,ridge):
    X=F[np.ix_(tr,cols)];mu=X.mean(0);sd=X.std(0)
    X=(X-mu)/sd;ym=y[tr].mean(0)
    co=la.solve(X.T@X+ridge*np.eye(len(cols)),X.T@(y[tr]-ym),assume_a='pos')
    return ((F[np.ix_(targets,cols)]-mu)/sd)@co+ym
