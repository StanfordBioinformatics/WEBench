# WHY: Consolidate weight-only predictors and compare reconstruction rules on withheld intact weights; no network behavior is used.
import numpy as np
from scipy.fft import dct
from scipy.optimize import minimize
from scipy.special import logsumexp
z=np.load('/work/source.npz');q=np.load('/work/initial.npz')
anc=np.load('/work/anchored_cv.npz',allow_pickle=True); ar=anc['results'].item()
good=anc['good'];bad=anc['bad'];order=np.r_[good,bad]
X0=dct(q['W1'].reshape(12,2,48),norm='ortho',axis=-1)
Y=dct(z['W1'].reshape(12,2,48),norm='ortho',axis=-1)
baseall=anc['base'];basecv=anc['basecv']
feat=np.load('/work/combined_features.npz')
sf=np.load('/work/all_summary_features.npz');summ={n:sf['X'][:,i] for i,n in enumerate(sf['names'])}
# Features present only in the earlier compact pool.
old=np.load('/work/compact_repair_models.npz',allow_pickle=True)
for i,n in enumerate(old['names']):summ.setdefault(n,old['X'][:,i])
cr=old['results'].item()
ur=np.load('/work/update_compact_models.npz',allow_pickle=True)['results'].item()
groups=[('HRmean',0,0),('STmean',1,0),('HRslope',0,1),('STslope',1,1),
        ('HRquad',0,2),('STquad',1,2),('bias',None,None)]
def base(tr):
    out=np.zeros_like(Y)
    for m in range(2):
        for k in range(48):
            ks=np.array([0]) if m==0 and k==0 else np.arange(max(0,k-2),min(48,k+3))
            xx=X0[tr,m][:,ks].ravel();yy=Y[tr,m][:,ks].ravel()
            if m==0 and k==0:
                c=np.linalg.lstsq(np.column_stack([xx,np.ones(len(xx))]),yy,rcond=None)[0]
                out[:,m,k]=c[0]*X0[:,m,k]+c[1]
            else:out[:,m,k]=X0[:,m,k]*(xx@yy)/(xx@xx+1e-12)
    return out
foldbase={int(j):base(good[good!=j]) for j in good}
pools=[]
for key,m,k in groups:
    target=z['b1'] if key=='bias' else Y[:,m,k]
    models=[]
    if key!='bias':
        pred=np.r_[basecv[:,m,k],baseall[bad,m,k]]
        score=float(np.mean((pred[:9]-target[good])**2))
        models.append(('initial',score,pred,np.ones(12)*.25))
        seen=set()
        for score,conf in ar[key]:
            name,center,norm,power,ridge=conf
            if name in seen:continue
            seen.add(name)
            F=feat[name];F=F-F.mean(axis=0) if center else F
            F=F/np.maximum(np.linalg.norm(F,axis=1,keepdims=True),1e-10)**norm
            K=F@F.T;K/=np.trace(K)/12+1e-12
            s,u=np.linalg.eigh(K);K=(u*np.maximum(s,1e-10)**power)@u.T
            K/=np.trace(K)/12;K+=1
            pp=[];lev=[]
            for j in order:
                tr=good[good!=j] if j in good else good
                bb=foldbase[int(j)] if j in good else baseall
                c=np.linalg.solve(K[np.ix_(tr,tr)]+ridge*np.eye(len(tr)),K[tr,j])
                pp.append(bb[j,m,k]+c@(target[tr]-bb[tr,m,k]));lev.append(c@c)
            models.append(('anchor:'+name,float(score),np.array(pp),np.array(lev)))
            if len(seen)>=5:break
    choices=list(cr.get(key,[]))+list(ur.get(key,[]))
    choices.sort(key=lambda r:r[0]);seen=set()
    for rec in choices:
        score,ns,ridge=rec[:3]
        ns=tuple(ns)
        if ns in seen:continue
        seen.add(ns)
        F=np.column_stack([summ[n] for n in ns])
        F=(F-F[good].mean(axis=0))/np.maximum(F[good].std(axis=0),1e-10)
        F=np.column_stack([np.ones(12),F])
        pp=[];lev=[]
        for j in order:
            tr=good[good!=j] if j in good else good
            G=F[tr]
            inv=np.linalg.inv(G.T@G+np.diag([0]+[ridge]*len(ns)))
            c=F[j]@inv@G.T
            pp.append(c@target[tr]);lev.append(c@c)
        models.append(('compact:'+','.join(ns),float(score),np.array(pp),np.array(lev)))
        if len(seen)>=5:break
    pools.append(models)
    print(key,'models',len(models))
# Norm predictor is a modest weight-only calibration, with residual uncertainty retained.
n2=np.sum(z['W1']**2,axis=1)+z['b1']**2
v=np.sum(z['W2']**2-q['W2']**2,axis=0)
F=np.column_stack([np.ones(12),(v-v[good].mean())/v[good].std()])
normpred=[];normcv=[]
for j in order:
    tr=good[good!=j] if j in good else good
    c=np.linalg.solve(F[tr].T@F[tr]+np.diag([0,2]),F[tr].T@n2[tr])
    normpred.append(F[j]@c)
normpred=np.array(normpred)
normsigma=max(.25,float(np.sqrt(np.mean((normpred[:9]-n2[good])**2))))
higherr=np.mean((basecv[:,:,3:]-Y[good,:,3:])**2,axis=0).sum()
print('norm-calibration squared-norm rms',normsigma,'unpredicted high-frequency energy',higherr)
predictions={method:np.zeros((12,7)) for method in ['mean','mode','norm_mode']}
for jj,j in enumerate(order):
    mus=[];vs=[];logs=[]
    for models in pools:
        mu=np.array([r[2][jj] for r in models])
        vv=np.array([max(r[1],1e-5)*(1+r[3][jj]) for r in models])
        # Equal mass per model family; predictive uncertainty downweights extrapolation.
        lp=np.zeros(len(models))-np.log(len(models))
        mus.append(mu);vs.append(vv);logs.append(lp)
    mean=np.array([np.sum(mu/vv)/np.sum(1/vv) for mu,vv in zip(mus,vs)])
    predictions['mean'][jj]=mean
    bb=basecv[jj] if jj<9 else baseall[j]
    fixed=float(np.sum(bb[:,3:]**2))
    def objective(x,use_norm):
        val=0.
        for h in range(7):
            val-=logsumexp(logs[h]-.5*np.log(vs[h])-.5*(x[h]-mus[h])**2/vs[h])
        if use_norm:
            sq=float(np.sum(x[:6]**2)+x[6]**2+fixed+higherr)
            val+=.5*((sq-normpred[jj])/normsigma)**2
        return val
    starts=[mean]
    for h in range(7):
        for val in [mus[h][np.argmin(vs[h])],mus[h].min(),mus[h].max()]:
            st=mean.copy();st[h]=val;starts.append(st)
    for name,use in [('mode',False),('norm_mode',True)]:
        best=None
        for st in starts:
            opt=minimize(objective,st,args=(use,),method='L-BFGS-B',bounds=[(-1.5,1.5)]*6+[(-.6,.6)],
                         options={'maxiter':150,'ftol':1e-10})
            if best is None or opt.fun<best.fun:best=opt
        predictions[name][jj]=best.x
target=np.column_stack([Y[good,0,0],Y[good,1,0],Y[good,0,1],Y[good,1,1],Y[good,0,2],Y[good,1,2],z['b1'][good]])
for name,p in predictions.items():
    err=np.mean((p[:9]-target)**2,axis=0)
    weighted=float(err@np.array([1,1,.5,.5,1/3,1/3,.2]))
    print('\n',name,'CV component MSE',err,'weighted sum',weighted)
    print('missing coefficients in order HRmean STmean HRslope STslope HRquad STquad bias:\n',p[9:])
np.savez('/work/final_rule_comparison.npz',**predictions,order=order,target=target,pools=np.array(pools,dtype=object),
         normpred=normpred,normsigma=normsigma,higherr=higherr)
