# WHY: Sample a bounded, summary-statistic sensor posterior under the Gaussian
# moment model. This uses no labels, classifier outputs, or hidden activations.
from pathlib import Path
code=r'''
import numpy as np, time
from scipy.special import ndtr, ndtri
exec(open("/work/inference.py").read())
def run_chain(seed, start, sweeps=35000, burn=5000, thin=5):
    rng=np.random.default_rng(seed)
    q=start[:12].copy()
    A,T=matrices(q)
    eta=A@mu+start[12:]
    eta=np.clip(eta,A@mu-1.499999,A@mu+1.499999)
    steps=np.array([[.105,.12],[.145,.12],[.13,.12],
                    [.16,.12],[.18,.12],[.17,.085]])
    accepted=np.zeros(6); proposed=np.zeros(6)
    allaccept=np.zeros(6); allprop=np.zeros(6)
    draws=[]
    def objective(T,q,B):
        return -2*n*np.sum(q[6:])-.5*np.sum((K@T@B)*T)
    for it in range(sweeps):
        # Exact one-coordinate draws for the bounded mean conditional.
        Q=n*(T.T@K@T)
        center=A@mu
        delta=eta-m
        for i in rng.permutation(12):
            cm=m[i]-(Q[i]@delta-Q[i,i]*delta[i])/Q[i,i]
            sd=1/np.sqrt(Q[i,i])
            lo=ndtr((center[i]-1.5-cm)/sd)
            hi=ndtr((center[i]+1.5-cm)/sd)
            u=np.clip(lo+(hi-lo)*rng.random(),1e-15,1-1e-15)
            eta[i]=cm+sd*ndtri(u)
            delta[i]=eta[i]-m[i]
        B=(n-1)*S+n*np.outer(delta,delta)
        ll=objective(T,q,B)
        for b,ix in enumerate(planes):
            global_move=rng.random()<.08
            if global_move:
                tp=rng.uniform(-lim,lim); lp=rng.uniform(-.4,.4)
            else:
                tp=q[b]+steps[b,0]*rng.normal()
                lp=q[b+6]+steps[b,1]*rng.normal()
            proposed[b]+=not global_move
            allprop[b]+=1
            if not (-lim<=tp<=lim and -.4<=lp<=.4): continue
            co,si=np.cos(tp),np.sin(tp)
            R=np.array([[co,-si],[si,co]])
            Ab=np.exp(lp)*R
            if np.any(np.abs(eta[ix]-Ab@mu[ix])>1.5): continue
            Tp=T.copy()
            Tp[np.ix_(ix,ix)]=np.exp(-lp)*R.T
            qp=q.copy(); qp[b]=tp; qp[b+6]=lp
            llp=objective(Tp,qp,B)
            if np.log(rng.random())<llp-ll:
                q=qp; T=Tp; A[np.ix_(ix,ix)]=Ab; ll=llp
                accepted[b]+=not global_move
                allaccept[b]+=1
        if it<burn and (it+1)%250==0:
            rates=accepted/np.maximum(proposed,1)
            steps*=np.exp(np.clip(rates-.36,-.2,.2))[:,None]
            accepted[:]=0; proposed[:]=0
        if it>=burn and (it-burn)%thin==0:
            draws.append(np.r_[q,eta])
    return np.asarray(draws),allaccept/allprop,steps

if __name__=="__main__":
    start=np.load("/work/point_estimates.npz")["joint"]
    chains=[]; t0=time.time()
    for i in range(4):
        st=start.copy()
        if i==1: st[0]=lim-.02
        if i==2: st[5]=-lim+.02
        if i==3: st[:6]*=.5
        samples,rates,steps=run_chain(9200+i,st)
        chains.append(samples)
        print("chain",i,"acceptance",np.round(rates,3),"seconds",round(time.time()-t0,1),flush=True)
    chains=np.asarray(chains)
    np.save("/work/sensor_posterior.npy",chains)
    # Conventional between-chain diagnostic (also reported separately for means).
    ns=chains.shape[1]
    within=chains.var(axis=1,ddof=1).mean(axis=0)
    between=ns*chains.mean(axis=1).var(axis=0,ddof=1)
    rhat=np.sqrt(((ns-1)/ns*within+between/ns)/within)
    print("Rhat:",np.round(rhat,4))
    flat=chains.reshape(-1,24)
    print("angle means degrees",np.round(flat[:,:6].mean(axis=0)*180/np.pi,3))
    print("angle SD degrees",np.round(flat[:,:6].std(axis=0)*180/np.pi,3))
    print("gain means",np.round(np.exp(flat[:,6:12]).mean(axis=0),4))
    print("gain SD",np.round(np.exp(flat[:,6:12]).std(axis=0),4))
    print("sensor population mean",np.round(flat[:,12:].mean(axis=0),4))
    print("sensor population mean SD",np.round(flat[:,12:].std(axis=0),4))
'''
Path("/work/sample_sensor.py").write_text(code)
exec(compile(code,"/work/sample_sensor.py","exec"))
