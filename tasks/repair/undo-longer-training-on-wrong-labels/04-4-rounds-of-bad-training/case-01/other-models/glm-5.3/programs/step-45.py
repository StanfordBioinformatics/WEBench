# WHY: Build MATCHED surrogates: per-group within-breed direction scales (sFwC/sFwD smaller than
# sFwH so look-alike groups are closer than hounds, matching the real Pc/P~0.96, Sc/P~0.81), high
# noise/phi to reach refc~1.19. For each: oracle 5-dir coefficients + ceiling gates + observables;
# check how the current W (fit on the old battery) predicts them (extrapolation test).
import numpy as np, time, pickle
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from rep import CATG,BUL,HND,SUPC,SUPD,gen,init_head,fwd,train,pred
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])
def gstats(pn,ph,Y):
    d=(pn==Y).astype(float)-(ph==Y).astype(float)
    m=d.mean()*100; s=d.std(ddof=1); return m, m-1.96*s/np.sqrt(len(d))
def build_means2(rng,H):
    U=np.linalg.qr(rng.standard_normal((128,24)))[0][:,:24]
    u0=U[:,0]; uA=U[:,1]; uG={0:U[:,2],1:U[:,3],2:U[:,4]}
    grp={b:(0 if b in CATG else (1 if b in HND else 2)) for b in range(12)}
    M=np.zeros((12,128))
    for b in range(12):
        g=grp[b]
        sFw = H['sFwH'] if g==1 else (H['sFwC'] if g==0 else H['sFwD'])
        M[b]=H['s0']*u0+H['sA']*(1 if g==0 else -1)*uA+H['sG']*uG[g]+sFw*U[:,6+b]+H['sFo']*U[:,18+(b%2)]+H['sFn']*U[:,22+(b%2)]
    return M
def basis5(C2):
    dc=C2[0]-C2[SUPC].mean(0); e1=dc/np.linalg.norm(dc)
    dd=C2[11]-C2[SUPD].mean(0); dd=dd-(dd@e1)*e1; e2=dd/np.linalg.norm(dd)
    def orth(v,base):
        for b in base: v=v-(v@b)*b
        n=np.linalg.norm(v)
        return v/n if n>1e-9 else None
    vh=orth(C2[HND].mean(0)-C2.mean(0),[e1,e2])
    base=[e1,e2]+([vh] if vh is not None else [])
    mc=orth(C2[CATG].mean(0)-C2.mean(0),base)
    base=base+([mc] if mc is not None else [])
    md=orth(C2[BUL].mean(0)-C2.mean(0),base)
    out=[e1,e2]
    for v in [vh,mc,md]:
        if v is not None: out.append(v)
    return out
def grpind(j):
    return (float(j==0), float(j in SUPC), float(j in HND), float(j in SUPD), float(j==11))
def feats(obs,j,nd):
    g=grpind(j); cat=g[0]+g[1]; dog=g[3]+g[4]
    f=[1.0, obs['tau_c'][j], obs['tau_d'][j], obs['bd'][j], obs['rown'][j],
       g[0],g[1],g[2],g[3],g[4],
       obs['tau_c'][j]*cat, obs['tau_d'][j]*dog, obs['bd'][j]*cat, obs['bd'][j]*dog,
       obs['refc'], obs['refd'], obs['an'], obs['rown'].mean(), obs['tc'], obs['td'],
       obs['P'], obs['Pc'], obs['Pd'], obs['Sc'], obs['Sd']]
    for k in range(2,nd): f.append(obs['taux'][k-2][j])
    return np.array(f)
def obs_of(C2,c2,a2,dirs):
    pair=lambda a,b: float(np.linalg.norm(C2[a]-C2[b]))
    return dict(tau_c=C2@dirs[0],tau_d=C2@dirs[1],taux=[C2@d for d in dirs[2:]],
                bd=c2-c2[HND].mean(), rown=np.linalg.norm(C2,axis=1),
                refc=float(np.linalg.norm(C2[0]-C2[SUPC].mean(0))), refd=float(np.linalg.norm(C2[11]-C2[SUPD].mean(0))),
                an=float(np.linalg.norm(a2)), tc=float(a2@np.sign(dirs[0])/128), td=float(a2@np.sign(dirs[1])/128),
                P=float(np.mean([pair(a,b) for a,b in [(3,4),(3,8),(3,9),(4,8),(4,9),(8,9)]])),
                Pc=float(np.mean([pair(0,j) for j in SUPC])), Pd=float(np.mean([pair(11,j) for j in SUPD])),
                Sc=float(np.mean([pair(a,b) for a,b in [(5,7),(5,10),(7,10)]])),
                Sd=float(np.mean([pair(a,b) for a,b in [(1,2),(1,6),(2,6)]])))
t00=time.time()
Wfit=pickle.load(open('/work/Wfit.pkl','rb')); W=Wfit['W']; mu=Wfit['mu']; sdv=Wfit['sd']
cases=[]; idx=0
for phi in [1.5,2.0,2.5]:
  for sig in [0.55,0.7]:
    for sFwCD in [0.5,0.75]:
      for seed in [0,1]:
        idx+=1
        H=dict(s0=2.0,sA=1.3,sG=0.8,sFwC=sFwCD,sFwD=sFwCD,sFwH=1.0,sFo=0.35,sFn=0.3,sigp=sig,sigc=sig*0.8)
        rng=np.random.default_rng(30000+idx)
        M=build_means2(rng,H)*phi
        H2=dict(H); H2['sigp']=sig*phi; H2['sigc']=sig*0.8*phi
        G,Y=gen(rng,M,H2,True); Gt,Yt=gen(rng,M,H2,False)
        hndx=np.isin(Yt,HND)
        Ah,ah,Ch,ch=init_head(rng)
        Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,1200,2e-3,5e-4,onecycle=True)
        A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
        ph=pred(Ah,ah,Ch,ch,Gt); hacc=(ph==Yt).mean()
        dirs=basis5(C2); nd=len(dirs)
        _,hd=fwd(A2,a2,C2,c2,Gt); _,hh=fwd(Ah,ah,Ch,ch,Gt)
        Lh=hh@Ch.T+ch; L2=hd@C2.T+c2
        Xs=np.stack([np.ones(len(hd))]+[hd@d for d in dirs],1)
        co=np.zeros((12,1+nd))
        for j in range(12): co[j]=np.linalg.lstsq(Xs,Lh[:,j]-L2[:,j],rcond=None)[0]
        # oracle gate
        Cr=C2.copy(); cr=c2+co[:,0]
        for k,d in enumerate(dirs): Cr=Cr+np.outer(co[:,1+k],d)
        pno=pred(A2,a2,Cr,cr,Gt)
        g1o=gstats(pno,ph,Yt); g2o=gstats(pno[hndx],ph[hndx],Yt[hndx])
        obs=obs_of(C2,c2,a2,dirs)
        Xc=np.stack([feats(obs,j,nd) for j in range(12)])
        # predicted with old W
        coefp=((Xc-mu)/sdv)@W
        Crp=C2.copy(); crp=c2+coefp[:,0]
        for k,d in enumerate(dirs): Crp=Crp+np.outer(coefp[:,1+k],d)
        pnp=pred(A2,a2,Crp,crp,Gt)
        g1p=gstats(pnp,ph,Yt); g2p=gstats(pnp[hndx],ph[hndx],Yt[hndx])
        okp=(g1p[1]>=-8)and(g2p[1]>=-8)
        print('M%02d phi%.1f sig%.2f sfw%.2f s%d hacc=%.2f refc=%.2f rown=%.2f Pc/P=%.2f Sc/P=%.2f | orc g1=%5.1f g2=%5.1f | oldW g1=%6.2f (%6.2f) g2=%6.2f (%6.2f) %s'%(
            idx,phi,sig,sFwCD,seed,hacc,obs['refc'],obs['rown'].mean(),obs['Pc']/obs['P'],obs['Sc']/obs['P'],g1o[0],g2o[0],g1p[0],g1p[1],g2p[0],g2p[1],'PASS' if okp else 'FAIL'))
        cases.append(dict(hacc=hacc,obs=obs,co=co,nd=nd,X=Xc,phi=phi,sig=sig,sFwCD=sFwCD,seed=seed,
                          g1o=g1o[0],g2o=g2o[0],g1p=g1p[0],g1pl=g1p[1],g2p=g2p[0],g2pl=g2p[1]))
pickle.dump(cases,open('/work/matched2.pkl','wb'))
print('\nREAL: refc=1.188 rown=1.075 Pc/P=%.3f Sc/P=%.3f an=0.717'%(1.351/1.403,1.132/1.403))
print('total %.1f s'%(time.time()-t00))
