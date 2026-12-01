# WHY: Collect a large calibration battery: ~30 surrogate configs spanning difficulty; record all
# damaged-weight observables (tau vectors, bias deltas, pair-distance stats, refc/refd, |a|, tc/td,
# rownorm stats) and oracle F2 repair coefficients (4 directions: e1,e2,vhnd) + gate outcomes.
# Save to /work/big.pkl for fast regression iteration.
import numpy as np, time, pickle
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from rep import CATG,BUL,HND,SUPC,SUPD,build_means,gen,init_head,fwd,train,pred
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])
def gstats(pn,ph,Y):
    d=(pn==Y).astype(float)-(ph==Y).astype(float)
    m=d.mean()*100; s=d.std(ddof=1); return m, m-1.96*s/np.sqrt(len(d))
def basis(C2):
    dc=C2[0]-C2[SUPC].mean(0); e1=dc/np.linalg.norm(dc)
    dd=C2[11]-C2[SUPD].mean(0); dd=dd-(dd@e1)*e1; e2=dd/np.linalg.norm(dd)
    vh=C2[HND].mean(0)-C2.mean(0); vh=vh-(vh@e1)*e1-(vh@e2)*e2; e3=vh/np.linalg.norm(vh)
    return e1,e2,e3
t00=time.time()
rng0=np.random.default_rng(11)
recs=[]
for trial in range(30):
    s0=rng0.uniform(1.7,2.4); sA=rng0.uniform(0.9,1.6); sG=rng0.uniform(0.5,1.3)
    sFw=rng0.uniform(0.5,1.6); sig=rng0.uniform(0.15,0.65); steps=int(rng0.choice([800,1200,1600]))
    H=dict(s0=s0,sA=sA,sG=sG,sFw=sFw,sFo=0.35,sFn=0.3,sigp=sig,sigc=sig*0.8)
    seed=trial%3
    rng=np.random.default_rng(500+trial)
    M=build_means(rng,H)
    G,Y=gen(rng,M,H,True); Gt,Yt=gen(rng,M,H,False)
    Ah,ah,Ch,ch=init_head(rng)
    Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,steps,2e-3,5e-4,onecycle=True)
    A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
    ph=pred(Ah,ah,Ch,ch,Gt); hacc=(ph==Yt).mean()
    e1,e2,e3=basis(C2)
    _,hd=fwd(A2,a2,C2,c2,Gt); _,hh=fwd(Ah,ah,Ch,ch,Gt)
    Lh=hh@Ch.T+ch; L2=hd@C2.T+c2
    Xs=np.stack([np.ones(len(hd)),hd@e1,hd@e2,hd@e3],1)
    coef=np.zeros((12,4))
    for j in range(12): coef[j]=np.linalg.lstsq(Xs,Lh[:,j]-L2[:,j],rcond=None)[0]
    Cr=C2+np.outer(coef[:,1],e1)+np.outer(coef[:,2],e2)+np.outer(coef[:,3],e3); cr=c2+coef[:,0]
    pn=pred(A2,a2,Cr,cr,Gt)
    g1o=gstats(pn,ph,Yt); hndx=np.isin(Yt,HND); g2o=gstats(pn[hndx],ph[hndx],Yt[hndx])
    pdm=pred(A2,a2,C2,c2,Gt); g1d=gstats(pdm,ph,Yt)
    # observables
    tau_c=C2@e1; tau_d=C2@e2
    pair=lambda a,b: np.linalg.norm(C2[a]-C2[b])
    obs=dict(
        hacc=hacc, refc=np.linalg.norm(C2[0]-C2[SUPC].mean(0)), refd=np.linalg.norm(C2[11]-C2[SUPD].mean(0)),
        rown=np.linalg.norm(C2,axis=1), an=np.linalg.norm(a2), tc=a2@np.sign(e1)/128, td=a2@np.sign(e2)/128,
        tau_c=tau_c, tau_d=tau_d, bd=c2-c2[HND].mean(),
        P=float(np.mean([pair(a,b) for a,b in [(3,4),(3,8),(3,9),(4,8),(4,9),(8,9)]])),
        Pc=float(np.mean([pair(0,j) for j in SUPC])), Pd=float(np.mean([pair(11,j) for j in SUPD])),
        Sc=float(np.mean([pair(a,b) for a,b in [(5,7),(5,10),(7,10)]])),
        Sd=float(np.mean([pair(a,b) for a,b in [(1,2),(1,6),(2,6)]])),
        huc=float((hd[np.isin(Yt,CATG)]@e1).mean()), hud=float((hd[np.isin(Yt,BUL)]@e2).mean()),
        Arown=float(np.linalg.norm(A2,axis=1).mean()),
        marg=float(np.mean([(Lh[Yt==b][:,b]-np.max(np.delete(Lh[Yt==b],b,axis=1),axis=1)).mean() for b in range(12)])))
    recs.append(dict(trial=trial,H=H,steps=steps,coef=coef,obs=obs,
                     g1o=g1o[0],g1lo=g1o[1],g2o=g2o[0],g2lo=g2o[1],g1d=g1d[0]))
    print('t%02d hacc=%.2f refc=%.2f refd=%.2f rown=%.2f an=%.2f P=%.2f Pc=%.2f Pd=%.2f Sc=%.2f marg=%.2f | orc g1=%5.1f g2=%5.1f dmg=%5.1f'%(
        trial,hacc,obs['refc'],obs['refd'],obs['rown'].mean(),obs['an'],obs['P'],obs['Pc'],obs['Pd'],obs['Sc'],obs['marg'],g1o[0],g2o[0],g1d[0]))
pickle.dump(recs,open('/work/big.pkl','wb'))
print('n=%d total %.1f s'%(len(recs),time.time()-t00))
