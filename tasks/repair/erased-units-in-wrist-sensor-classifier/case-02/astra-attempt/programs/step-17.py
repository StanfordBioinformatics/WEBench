# WHY: Assemble and calibrate a weight-only reconstruction ensemble, then write a submission candidate.
from pathlib import Path
Path('/work/repair_design.py').write_text(r'''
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
''')
import sys,json,numpy as np
from scipy.optimize import minimize
sys.path.insert(0,'/work')
import repair_design as r
def saved_pred(file,meta,match):
    records=json.load(open(meta));i=next(i for i,v in enumerate(records) if match(v))
    return np.load(file)['p'+str(i)]
P0=saved_pred('/work/centered_transfer_cv.npz','/work/centered_transfer_results.json',
             lambda v:v[3:]==['mix',1,16,'constant'])
P1=saved_pred('/work/centered_transfer_cv.npz','/work/centered_transfer_results.json',
             lambda v:v[3:]==['proj',.5,16,'constant'])
P2=saved_pred('/work/gram_cv.npz','/work/gram_results.json',
             lambda v:v[3:]==['proj',True,'rbf_b3_m0',3])
P3=saved_pred('/work/gram_cv.npz','/work/gram_results.json',
             lambda v:v[3:]==['proj',True,'summary_b4_m1',30])
P4=saved_pred('/work/norm_cv.npz','/work/norm_results.json',
             lambda v:v[2:]==[[0,5,6,2],4,1])
P5=saved_pred('/work/joint_cv.npz','/work/joint_results.json',
             lambda v:v[3]==[.1,0,1])
stack=np.array([P0,P1,P2,P3,P4,P5]);T=r.B[r.keep];Q=r.Q
# A small quadratic penalty discourages brittle mixture coefficients.
def mixture(pred,target,penalty=.003):
    pp=pred.reshape(len(pred),-1);yy=target.ravel()
    scale=np.sum(yy*yy)
    H=pp@pp.T/scale;g=pp@yy/scale
    prior=np.ones(len(pred))/len(pred)
    fun=lambda w:(w@H@w-2*g@w+penalty*np.sum((w-prior)**2),
                  2*H@w-2*g+2*penalty*(w-prior))
    sol=minimize(fun,prior,jac=True,bounds=[(0,1)]*len(prior),
                 constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(len(w))},
                 method='SLSQP',options={'ftol':1e-12})
    return sol.x
w=mixture(stack,T)
cv=np.einsum('m,mij->ij',w,stack)
actual=np.array([r.signature(r.keep,r.lost),
                r.signature(r.keep,r.lost,'proj',.5),
                r.gram(r.keep,r.lost,'rbf_b3_m0',3),
                r.gram(r.keep,r.lost,'summary_b4_m1',30),
                r.normcorrect(r.keep,r.lost),
                r.joint(r.keep,r.lost)])
answer=np.einsum('m,mij->ij',w,actual)
print('global mixture coefficients',np.round(w,4))
print('global relative weight MSE',np.sum((cv-T)**2)/np.sum(T*T))
# Calibrate only the two specially supported directions; retain other ensemble directions.
calibration={}
for k,models in [(0,[([1,3],0),([1,3],1)]),
                 (1,[([4,5],0),([2,4,5],1)])]:
    Y=r.B@Q[:,k]
    dp=[];da=[]
    for cols,ridge in models:
        pp=[]
        for j in r.keep:
            tr=r.keep[r.keep!=j]
            pp.append(r.descriptor(tr,np.array([j]),Y,cols,ridge)[0])
        dp.append(np.array(pp));da.append(r.descriptor(r.keep,r.lost,Y,cols,ridge))
    pc=np.array([cv@Q[:,k]]+dp)
    pa=np.array([answer@Q[:,k]]+da)
    ww=mixture(pc,Y[r.keep],penalty=.03)
    old=cv@Q[:,k];new=ww@pc
    olda=answer@Q[:,k];newa=ww@pa
    cv+=np.outer(new-old,Q[:,k])
    answer+=np.outer(newa-olda,Q[:,k])
    calibration[str(k)]=ww.tolist()
    print('direction',k,'mixture',np.round(ww,4),'relative error',np.sum((new-Y[r.keep])**2)/np.sum(Y[r.keep]**2))
# Bias estimate: average closely related small parameter models.
biasmodels=[([0,2],0),([0,2,8],1),([0,2,3],1)]
biaspred=[];biasactual=[]
for cols,ridge in biasmodels:
    biaspred.append(np.array([r.descriptor(r.keep[r.keep!=j],np.array([j]),r.b,cols,ridge)[0] for j in r.keep]))
    biasactual.append(r.descriptor(r.keep,r.lost,r.b,cols,ridge))
bp=np.mean(biaspred,axis=0);ba=np.mean(biasactual,axis=0)
print('bias held-out RMSE',np.sqrt(np.mean((bp-r.b[r.keep])**2)))
print('final relative weight MSE',np.sum((cv-T)**2)/np.sum(T*T))
print('final 10-direction relative error',np.sum(((cv-T)@Q)**2)/np.sum((T@Q)**2))
print('missing row norms',np.linalg.norm(answer,axis=1))
print('missing row sums',answer.sum(1))
print('missing biases',ba)
np.savez('/work/answer.npz',W2_rows=np.asarray(answer,dtype=np.float64),b2_rows=np.asarray(ba,dtype=np.float64))
np.savez('/work/final_weight_validation.npz',predicted=cv,actual=T,bias_predicted=bp,
         bias_actual=r.b[r.keep],global_mixture=w)
with open('/work/final_design.json','w') as f:json.dump({'mixture':w.tolist(),'direction_calibration':calibration,
                                                     'bias_models':biasmodels},f)
