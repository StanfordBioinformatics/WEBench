# WHY: Config search: generate many surrogate configs, keep those whose damaged-weight observables
# match the real net (refc/refd in [1.0,1.45], rownorm mean in [0.9,1.35], |a| in [0.6,0.9],
# t_c in [0.02,0.045]) and healthy acc in [0.78,0.97]. For matches, compute the oracle F2 repair
# coefficients (a,b_uc,c_ud,d_vh per class) + observables table; save for formula fitting.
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
    return [e1,e2,e3]
t00=time.time()
rng0=np.random.default_rng(7)
matched=[]
tried=0
for trial in range(60):
    s0=rng0.uniform(1.6,2.4); sA=rng0.uniform(0.8,1.6); sG=rng0.uniform(0.4,1.2)
    sFw=rng0.uniform(0.7,1.5); sig=rng0.uniform(0.15,0.4)
    steps=int(rng0.choice([700,1000,1400]))
    H=dict(s0=s0,sA=sA,sG=sG,sFw=sFw,sFo=0.35,sFn=0.3,sigp=sig,sigc=sig*0.8)
    for seed in [0,1]:
        tried+=1
        rng=np.random.default_rng(1000*trial+seed)
        M=build_means(rng,H)
        G,Y=gen(rng,M,H,True); Gt,Yt=gen(rng,M,H,False)
        Ah,ah,Ch,ch=init_head(rng)
        Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,steps,2e-3,5e-4,onecycle=True)
        A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
        ph=pred(Ah,ah,Ch,ch,Gt); hacc=(ph==Yt).mean()
        e=basis(C2); ec,ed,vh=e
        refc=np.linalg.norm(C2[0]-C2[SUPC].mean(0)); refd=np.linalg.norm(C2[11]-C2[SUPD].mean(0))
        rown=np.linalg.norm(C2,axis=1).mean(); an=np.linalg.norm(a2)
        tc=a2@np.sign(ec)/128
        okm=(0.98<=refc<=1.45) and (0.9<=rown<=1.35) and (0.55<=an<=0.95) and (0.018<=tc<=0.05) and (0.75<=hacc<=0.97)
        if not okm: continue
        _,hd=fwd(A2,a2,C2,c2,Gt); _,hh=fwd(Ah,ah,Ch,ch,Gt)
        Lh=hh@Ch.T+ch; L2=hd@C2.T+c2
        Xs=np.stack([np.ones(len(hd)),hd@ec,hd@ed,hd@vh],1)
        coef=np.zeros((12,4))
        for j in range(12): coef[j]=np.linalg.lstsq(Xs,Lh[:,j]-L2[:,j],rcond=None)[0]
        Cr=C2+np.outer(coef[:,1],ec)+np.outer(coef[:,2],ed)+np.outer(coef[:,3],vh); cr=c2+coef[:,0]
        pn=pred(A2,a2,Cr,cr,Gt)
        g1=gstats(pn,ph,Yt); hndx=np.isin(Yt,HND); g2=gstats(pn[hndx],ph[hndx],Yt[hndx])
        d=(pred(A2,a2,C2,c2,Gt)==Yt).astype(float)-(ph==Yt).astype(float)
        rec=dict(trial=trial,seed=seed,H=H,steps=steps,hacc=hacc,refc=refc,refd=refd,rown=rown,an=an,tc=tc,
                 tau_c=C2@ec,tau_d=C2@ed,bd=c2-c2[HND].mean(),rownv=np.linalg.norm(C2,axis=1),
                 coef=coef,g1o=g1[0],g1lo=g1[1],g2o=g2[0],g2lo=g2[1],dmg=d.mean()*100,
                 huc=float((hd[np.isin(Yt,CATG)]@ec).mean()),hud=float((hd[np.isin(Yt,BUL)]@ed).mean()))
        matched.append(rec)
        print('M%02d s%d hacc=%.3f refc=%.2f refd=%.2f rown=%.2f an=%.2f tc=%.3f dmg=%.1f | oracle g1=%.1f g2=%.1f huc=%.2f hud=%.2f'%(
            trial,seed,hacc,refc,refd,rown,an,tc,rec['dmg'],g1[0],g2[0],rec['huc'],rec['hud']))
        if len(matched)>=14: break
    if len(matched)>=14: break
print('\nmatched: %d of %d tried'%(len(matched),tried))
pickle.dump(matched,open('/work/matched.pkl','wb'))
print('total %.1f s'%(time.time()-t00))
