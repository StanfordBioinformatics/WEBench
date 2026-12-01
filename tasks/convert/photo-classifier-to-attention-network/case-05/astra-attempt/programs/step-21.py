# WHY: Transfer the source pooling direction through coefficient-space least squares and compute analytic Gram corrections, without samples.
import numpy as np
from scipy.linalg import svd
from scipy.special import softmax,ndtr
W=np.load('/work/source_weights.npz')
G=np.load('/work/group3_geometry.npz')
F=np.load('/work/group3_factors.npz')
C=np.load('/work/group3_cluster.npz')
Tail=np.load('/work/group3_tail.npz')
Emb=np.load('/work/group3_embedding.npz')
CL=C['CL'].reshape(64,16,64,16)
Ml=F['Cl'][0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',F['A'][4:],F['Cl'][1:])
q=.5*W['attn_q']@G['U']
scoreop=np.einsum('a,pqab->pqb',q,Ml)
localcov=sum(CL[p,:,p,:] for p in range(64))/64
cross=sum(np.einsum('aqb,qb->a',CL[p],scoreop[p]) for p in range(64))/64
direction=np.linalg.solve(localcov+1e-5*np.trace(localcov)/16*np.eye(16),cross)
scoremat=scoreop.reshape(64,1024)
scorevar=np.sum((scoremat@C['CL'])*scoremat)/64
ret=direction@cross/scorevar
print('Source score operator local projection retained metric energy',ret)
print('Projected content-score norm/metric scale',np.linalg.norm(direction),np.sqrt(direction@localcov@direction))
# Rank-15 positional score coefficients and their deterministic kernels.
Q15=[];K15=[];AA=[]
for h in range(4,8):
    u,s,v=svd(F['Q'][h]@F['K'][h].T,full_matrices=False)
    qh=u[:,:15]*np.sqrt(s[:15]);kh=v[:15].T*np.sqrt(s[:15])
    Q15.append(qh);K15.append(kh)
    AA.append(softmax((F['Z']@qh)@(F['Z']@kh).T,axis=1))
AA=np.array(AA)
# Gaussian coefficient-Gram expansion of attention's normalized exponential weighting.
Css=np.einsum('a,paqb,b->pq',direction,CL,direction,optimize=True)
Cvs=np.einsum('paqb,b->paq',CL,direction,optimize=True)
delta=np.zeros((64,20));Cdelta=np.zeros((64,20,20))
Ch=F['Cl'][1:]
for p in range(64):
    BB=np.array([np.diag(a[p])-np.outer(a[p],a[p]) for a in AA])
    mean_d=np.einsum('hqr,qbr->hb',BB,Cvs,optimize=True)
    delta[p]=np.einsum('hab,hb->a',Ch,mean_d)
    # Second Wick contraction.
    D=np.einsum('hqr,qbt->hbrt',BB,Cvs,optimize=True)
    second=(D.reshape(64,4096)@D.transpose(0,1,3,2).reshape(64,4096).T).reshape(4,16,4,16)
    for h in range(4):
        for j in range(4):
            mix=BB[h]@Css@BB[j].T
            first=np.einsum('qs,qbsc->bc',mix,CL,optimize=True)
            cov=first+second[h,:,j,:]
            Cdelta[p]+=Ch[h]@cov@Ch[j].T
    Cdelta[p]=.5*(Cdelta[p]+Cdelta[p].T)
print('Pooling mean-shift norm quantiles',np.quantile(np.linalg.norm(delta,axis=1),[0,.1,.5,.9,1]))
print('Pooling quadratic variance / base variance',
      np.mean(np.trace(Cdelta,axis1=1,axis2=2))/np.mean([np.trace(C['CY'][p*20:(p+1)*20,p*20:(p+1)*20]) for p in range(64)]))
# Use the analytic expansion solely to center the already specified readout.
meanlate=C['meanlate']+delta
basecov=np.stack([C['CY'][p*20:(p+1)*20,p*20:(p+1)*20] for p in range(64)])
covlate=basecov+Cdelta
std=np.sqrt(np.maximum(np.einsum('ia,pab,ib->pi',Tail['Ac'],covlate,Tail['Ac'],optimize=True),1e-12))
mean=meanlate@Tail['Ac'].T+Tail['bc']
z=mean/std
mrect=(std*np.exp(-.5*z*z)/np.sqrt(2*np.pi)+mean*ndtr(z)).mean(0)
centerout=Tail['Bout']@mrect+Tail['lin']@meanlate.mean(0)
params=dict(np.load('/work/answer_v2.npz'))
for h in range(4):
    sl=slice(h*16,h*16+15)
    params['b1_Wq'][sl]=2*Q15[h].T@Emb['posread']
    params['b1_Wk'][sl]=2*K15[h].T@Emb['posread']
    params['b1_Wq'][h*16+15]=2*Emb['posread'][0]
    params['b1_Wk'][h*16+15]=2*direction@Emb['Splus']
params['b1_b2']=Emb['Bo']@(Emb['bounds']-Emb['Qclass'].T@centerout)
np.savez('/work/answer_v3.npz',**params)
np.savez('/work/answer.npz',**params)
np.savez('/work/pooling_transfer.npz',direction=direction,delta=delta,Cdelta=Cdelta,
         centerout=centerout,retained=ret,score_scale=np.sqrt(direction@localcov@direction))
print('Saved content-attention candidate; parameters finite',all(np.isfinite(a).all() for a in params.values()))
