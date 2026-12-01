# WHY: For a battery of surrogate configs (spanning difficulty around the real net's observables),
# compute oracle LS repair coefficients for three direction families (F1: {1,ucat,udog};
# F2: +vhnd; F3: +vhnd,mcat,mdog), evaluate exact gates, print coefficient tables and matching
# observables, and save everything for leave-one-out validation of averaged coefficients.
import numpy as np, time, pickle
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from rep import CATG,BUL,HND,SUPC,SUPD,build_means,gen,init_head,fwd,train,pred
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])
def gstats(pn,ph,Y):
    d=(pn==Y).astype(float)-(ph==Y).astype(float)
    m=d.mean()*100; s=d.std(ddof=1); return m, m-1.96*s/np.sqrt(len(d))
def basis(C2,k):
    dc=C2[0]-C2[SUPC].mean(0); e1=dc/np.linalg.norm(dc)
    dd=C2[11]-C2[SUPD].mean(0); dd=dd-(dd@e1)*e1; e2=dd/np.linalg.norm(dd)
    vh=C2[HND].mean(0)-C2.mean(0); vh=vh-(vh@e1)*e1-(vh@e2)*e2; e3=vh/np.linalg.norm(vh)
    mc=C2[CATG].mean(0)-C2.mean(0); mc=mc-(mc@e1)*e1-(mc@e2)*e2-(mc@e3)*e3; e4=mc/np.linalg.norm(mc)
    md=C2[BUL].mean(0)-C2.mean(0); md=md-(md@e1)*e1-(md@e2)*e2-(md@e3)*e3-(md@e4)*e4; e5=md/np.linalg.norm(md)
    if k==3: return [e1,e2]
    if k==4: return [e1,e2,e3]
    return [e1,e2,e3,e4,e5]
t00=time.time()
CFGS=[]
for sig,sG,sFw,steps in [(0.45,0.9,0.5,1000),(0.6,0.9,0.5,1000),(0.5,0.7,0.5,1500),
                         (0.65,0.9,0.5,1000),(0.55,1.1,0.7,1500),(0.4,0.8,0.6,2000)]:
    CFGS.append((dict(s0=2.0,sA=1.3,sG=sG,sFw=sFw,sFo=0.35,sFn=0.3,sigp=sig,sigc=sig*0.8),steps))
data=[]
for ci,(H,steps) in enumerate(CFGS):
  for seed in [0,1]:
    rng=np.random.default_rng(seed)
    M=build_means(rng,H)
    G,Y=gen(rng,M,H,True); Gt,Yt=gen(rng,M,H,False)
    Ah,ah,Ch,ch=init_head(rng)
    Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,steps,2e-3,5e-4,onecycle=True)
    A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
    ph=pred(Ah,ah,Ch,ch,Gt)
    hacc=(ph==Yt).mean()
    _,hd=fwd(A2,a2,C2,c2,Gt); _,hh=fwd(Ah,ah,Ch,ch,Gt)
    Lh=hh@Ch.T+ch; L2=hd@C2.T+c2
    # observables
    e=basis(C2,5)
    ucat,udog=e[0],e[1]
    refc=np.linalg.norm(C2[0]-C2[SUPC].mean(0)); refd=np.linalg.norm(C2[11]-C2[SUPD].mean(0))
    tc=a2@np.sign(ucat)/128; td=a2@np.sign(udog)/128
    rown=np.linalg.norm(C2,axis=1)
    bd=c2-c2[HND].mean()
    Dh=hd-hh
    rhoc=Dh[np.isin(Yt,CATG)].mean(0)@ucat; rhod=Dh[np.isin(Yt,BUL)].mean(0)@udog
    print('\n#### cfg%d s%d hacc=%.3f refc=%.2f refd=%.2f rown=%.2f |a|=%.2f tc=%.4f rhoc=%.2f rhod=%.2f'%(ci,seed,hacc,refc,refd,rown.mean(),np.linalg.norm(a2),tc,rhoc,rhod))
    print('   bd:',bd.round(3))
    fams={}
    for fam,nb in [('F1',2),('F2',3),('F3',5)]:
        dirs=basis(C2,nb+1)[:nb]
        Xs=np.stack([np.ones(len(hd))]+[hd@d for d in dirs],1)
        coef=np.zeros((12,1+nb))
        for j in range(12):
            coef[j]=np.linalg.lstsq(Xs,Lh[:,j]-L2[:,j],rcond=None)[0]
        Cr=C2.copy(); cr=c2+coef[:,0]
        for i,d in enumerate(dirs): Cr+=np.outer(coef[:,1+i],d)
        pn=pred(A2,a2,Cr,cr,Gt)
        g1=gstats(pn,ph,Yt); hndx=np.isin(Yt,HND); g2=gstats(pn[hndx],ph[hndx],Yt[hndx])
        fams[fam]=coef
        print('   %s: g1 %6.2f (%6.2f) g2 %6.2f (%6.2f)'%(fam,g1[0],g1[1],g2[0],g2[1]))
    print('   F2 coef (a, b_uc, c_ud, d_vh):'); print(fams['F2'].round(2))
    data.append(dict(ci=ci,seed=seed,hacc=hacc,refc=refc,refd=refd,rown=rown.mean(),anorm=np.linalg.norm(a2),
                     tc=tc,td=td,rhoc=rhoc,rhod=rhod,bd=bd,fams=fams))
pickle.dump(data,open('/work/fams.pkl','wb'))
print('total %.1f s'%(time.time()-t00))
