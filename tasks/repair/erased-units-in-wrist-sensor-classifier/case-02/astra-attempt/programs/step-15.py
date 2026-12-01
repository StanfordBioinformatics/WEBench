# WHY: Optimize joint weight-tensor consistency, then compare reconstructed held-out weight rows.
import numpy as np, scipy.linalg as la
from scipy.optimize import nnls, minimize
from scipy.spatial.distance import cdist
import json,time
z=np.load('/work/source_weights.npz')
A,B,C,D=[z[k] for k in ['W1','W2','W3','W4']]
a,c=z['b1'],z['b3']
keep=np.setdiff1d(np.arange(16),z['lost_units'].astype(int))
Q=np.load('/work/extended_features.npz')['Q']
Fc=np.column_stack([D.T,3*c,np.ones(320)])
U,s,_=la.svd(Fc,full_matrices=False)
V=.5*C+.5*U@((s*s/(s*s+10))[:,None]*(U.T@C))
H=(V-V.mean(0)).T@(V-V.mean(0))
def reconstruct(tr,targets):
    sx=V[:,tr].std(0);sy=B[tr].std(1)
    X=np.column_stack([(V[:,tr]-V[:,tr].mean(0))/sx,(c-c.mean())/c.std()])
    Y=np.column_stack([(B[tr].T-B[tr].mean(1))/sy,(a-a.mean())/a.std()])
    dist=cdist(X,X,'sqeuclidean');width=16*np.median(dist[np.triu_indices(320,1)])
    K=np.exp(-dist/width);Kq=np.exp(-cdist(Y,X,'sqeuclidean')/width)
    return (np.median(sy/sx)*Kq@la.solve(K+np.eye(320),
            V[:,targets]-V[:,targets].mean(0),assume_a='pos')+B[tr].mean()).T
ks=np.load('/work/incoming_kernels.npz')
names=['linear_b0_m0','linear_b3_m0','poly4_b1_m0','rbf_b3_m0','summary_b4_m0','summary_b16_m0']
kernels=[ks[k] for k in names]+[np.ones((320,320))]
ix=np.triu_indices(320,1)
design=np.column_stack([K[ix] for K in kernels])
nx=np.column_stack([np.ones(320),np.sum(A[:,:48]**2,1),np.sum(A[:,48:]**2,1),a*a])
settings=[(g,n,p) for g,n in [(0,0),(.1,0),(1,0),(10,0),(0,1),(.1,1),(1,1),(0,10),(1,10)] for p in [1]]
preds=[[] for _ in settings];t=time.time()
for j in keep:
    tr=keep[keep!=j];unknown=np.setdiff1d(np.arange(16),tr)
    P=reconstruct(tr,unknown)
    Bt=B[tr]
    Kknown=Bt.T@Bt
    co=nnls(design,Kknown[ix])[0]
    K=sum(t*K for t,K in zip(co,kernels))*16/len(tr)
    G=Bt@Bt.T; it=np.triu_indices(len(tr),1)
    coH=np.linalg.lstsq(np.column_stack([H[np.ix_(tr,tr)][it],np.ones(len(it[0]))]),G[it],rcond=None)[0]
    HG=coH[0]*H+coH[1]
    mask=np.ones((16,16));mask[np.ix_(tr,tr)]=0;np.fill_diagonal(mask,0)
    normtarget=np.maximum(nx@np.linalg.lstsq(nx,np.sum(Bt*Bt,0),rcond=None)[0]*16/len(tr),0)
    for k,(g,n,prior) in enumerate(settings):
      def fun(flat):
        M=B.copy();M[unknown]=flat.reshape(len(unknown),320)
        GG=M@M.T
        E=(GG-HG)*mask
        colnorm=np.sum(M*M,0)
        delta=colnorm-normtarget
        R=M[unknown]-P
        val=np.sum(E*E)+prior*np.sum(R*R)
        grad=4*E@M
        if g:
            val+=g*(np.sum(GG*GG)-2*np.sum((M@K)*M))
            grad+=4*g*(GG@M-M@K)
        if n:
            val+=n*np.sum(delta*delta)
            grad+=4*n*M*delta
        grad=grad[unknown]+2*prior*R
        return val,grad.ravel()
      opt=minimize(fun,P.ravel(),jac=True,method='L-BFGS-B',
                   options={'maxiter':120,'ftol':1e-9})
      pred=opt.x.reshape(len(unknown),320)[np.flatnonzero(unknown==j)[0]]
      preds[k].append(pred)
results=[]
T=B[keep]
for setting,pp in zip(settings,preds):
 P=np.array(pp)
 mse=np.sum((P-T)**2)/np.sum(T*T)
 pmse=np.sum(((P-T)@Q)**2)/np.sum((T@Q)**2)
 corr=np.corrcoef(P.ravel(),T.ravel())[0,1]
 results.append((float(mse),float(pmse),float(corr),setting))
print('elapsed',round(time.time()-t,2))
for r in sorted(results):print(r)
np.savez('/work/joint_cv.npz',**{'p'+str(i):np.array(p) for i,p in enumerate(preds)})
with open('/work/joint_results.json','w') as f:json.dump(results,f)
