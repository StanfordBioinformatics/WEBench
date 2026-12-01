# WHY: Build an analytic two-layer repair from the measured role-specific weight envelopes and contrast alignments.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
src=r'''
exec(open('/work/geom.py').read())

def build():
    FF=ren(F); uc,sc,_=np.linalg.svd(FF-FF.mean(0),full_matrices=False)
    p=np.linalg.norm(A@uc[:,:12],axis=1)
    live=np.clip(np.maximum((p-.18)/.16,(np.abs(B).max(0)-.09)/.065),0,1)
    ok=live>.75
    # Envelope estimates on structured rather than nominally idle units
    probs=[.025,.08,.17,.3,.45,.58,.72,.86,.93,.975]
    quant=np.quantile(B[:,ok],probs,axis=1).T
    ref=quant[N].mean(0)
    l=B.copy()
    for s in D:
        own=ref-quant[s]
        grp=(ref-quant[D]).mean(0)
        env=np.interp(B[s],quant[s],.55*own+.45*grp)
        prior=.037 + .25*np.maximum(-.038-B[s],0)
        shift= .62*env + .38*prior
        # Weakly activity-dependent mean decrement from the nonnegative readout input
        shift+= .0035*np.tanh((A.mean(1)-.002)/.014)
        l[s]+= live*np.clip(shift,.019,.15)
    Y,H=geom(A,l)
    sel=std(.56*std(l)+.44*H)
    for r in np.unique(R):
        ds=D[R==r]
        # Signed evidence for a surplus on donor-associated synapses
        support=.56*std(np.max(sel[ds],axis=0),0)+.44*std(sel[ds].mean(0),0)
        non=np.array([x for x in range(12) if x!=r and x not in ds])
        support=std(support-.23*std(sel[non].max(0),0),0)
        env=np.interp(B[r],quant[r],quant[r]-ref)
        common=.5*(B[r,ok].mean()-B[N][:,ok].mean())+.5*.027
        shift=.47*env+.53*common+.031*np.tanh(.94*support)
        l[r]-= live*np.clip(shift,-.024,.085)
    # Approximate the signed backprop weight contrasts during the high-loss portion of the fine-tune.
    Y,H=geom(A,l)
    sel=std(.57*std(l)+.43*H)
    gate=.14+.86*expit(2.*sel[D]+.35*std(A.mean(1),0))
    contrast=(.85*(l[R]-l[D])+.15*(B[R]-B[D]))/.095
    ui=live*np.tanh(contrast)*gate
    # A nonnegative channel-direction dictionary derived solely from the weight profiles.
    vp=.13 + np.logaddexp(0,1.90*(Y[D]+.13))/1.5
    vp/=np.sqrt(.50+.50*np.mean(vp**2,axis=0,keepdims=True))
    vp/=vp.mean(1,keepdims=True)
    # Estimate common channel drift, controlling for nonspecific differences in trained units.
    y=A.mean(1)
    wg=np.sqrt(live*.94+.06)
    Xc=np.c_[np.ones(128), live, p-p.mean(),a-a.mean(),l.mean(0)-l.mean(),l.std(0)-l.std(0).mean()]
    other=live*np.tanh(std((l[N].mean(0)-l[D].mean(0)),0)*.9)
    X=np.column_stack([ui.T, other])
    Q=np.eye(128)-(Xc*wg[:,None])@np.linalg.pinv(Xc*wg[:,None])
    xr=Q@(X*wg[:,None]);yr=Q@(y*wg)
    prior=np.r_[np.full(6,.014),.0025]
    prec=np.diag(np.r_[np.full(6,10.),18.])
    co=np.linalg.solve(xr.T@xr+prec,xr.T@yr+prec@prior)
    co=np.clip(co,0.,.032)
    dc=X@co
    # Limit the global offset since the absolute, class-independent movement is uncertain.
    dc=dc-.6*np.mean(dc[ok])*live
    # Selective component; use pooled amplitude due to ill conditioning for individual donors.
    dslope=np.full(6,.022)
    delta=-(ui*dslope[:,None]).T@(vp-1)-dc[:,None]
    biasdelta=-dc
    diag=dict(live=live,ui=ui,vp=vp,co=co,dc=dc,delta=delta,sel=sel,yr=yr,xr=xr,p=p)
    return l,delta,biasdelta,diag
l,da,db,diag=build()
'''
open('/work/design.py','w').write(src)
exec(src)
print('Readout mean/std and ft inverse shift rms by class')
print(np.c_[l.mean(1),l.std(1),np.mean(l-B,axis=1),np.std(l-B,axis=1)])
print('common component coefficients',diag['co'])
print('fc1 edit mean,std,extrema,tails',da.mean(),da.std(),np.quantile(da,[0,.01,.1,.9,.99,1]),'common sd',diag['dc'].std())
print('common-coeff leastsquares (no prior)',np.linalg.lstsq(diag['xr'],diag['yr'],rcond=None)[0])
print('fc1 row-mean correlations with donor-recipient contrasts after correction')
print(np.corrcoef((A+da).mean(1),(l[R]-l[D]))[0,1:])
print("path-weight row centers normalized, before / after")
print(np.c_[(J@B@A).mean(1), (J@l@(A+da)).mean(1)])
