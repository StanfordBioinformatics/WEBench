# WHY: Regenerate the 72-case battery, save to disk, then evaluate: single regressions at several
# lambdas, blends across lambdas, and boost grids (scaling constant/slope terms), all at the exact
# gate level in LOO. Pick the most robust recipe and compute the final real-net coefficients.
import numpy as np, time, pickle
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from rep import CATG,BUL,HND,SUPC,SUPD,gen,init_head,fwd,train,pred,build_means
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
def featsA(obs,j,nd):
    g=grpind(j); cat=g[0]+g[1]; dog=g[3]+g[4]
    f=[1.0, obs['tau_c'][j], obs['tau_d'][j], obs['bd'][j], obs['rown'][j],
       g[0],g[1],g[2],g[3],g[4],
       obs['tau_c'][j]*cat, obs['tau_d'][j]*dog, obs['bd'][j]*cat, obs['bd'][j]*dog,
       obs['refc'], obs['refd'], obs['an'], obs['rown'].mean(), obs['tc'], obs['td'],
       obs['P'], obs['Pc'], obs['Pd'], obs['Sc'], obs['Sd']]
    for k in range(2,nd): f.append(obs['taux'][k-2][j])
    return np.array(f)
def featsB(obs,j,nd):
    f=list(featsA(obs,j,nd))
    g=grpind(j); cat=g[0]+g[1]; dog=g[3]+g[4]
    f+=[obs['Pc']/obs['P'], obs['Sd']/obs['P'], obs['Pd']/obs['P'], obs['Sc']/obs['P'],
        obs['refc']/obs['rown'].mean(), obs['an']/obs['rown'].mean()]
    for k in range(2,nd): f.append(obs['taux'][k-2][j]*(cat if k==3 else (dog if k==4 else g[2])))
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
def make_case(H,phi,sig,seed,m2=False):
    rng=np.random.default_rng(seed)
    M=(build_means2 if m2 else build_means)(rng,H)*phi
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
    obs=obs_of(C2,c2,a2,dirs)
    XA=np.stack([featsA(obs,j,nd) for j in range(12)])
    XB=np.stack([featsB(obs,j,nd) for j in range(12)])
    return dict(hacc=hacc,obs=obs,co=co,dirs=dirs,nd=nd,C2=C2,c2=c2,A2=A2,a2=a2,Gt=Gt,Yt=Yt,ph=ph,hndx=hndx,XA=XA,XB=XB)
t00=time.time()
cases=[]
for phi in [1.0,1.25,1.5]:
  for sig in [0.25,0.4,0.55]:
    for sFw in [0.6,1.0]:
      for seed in [0,1]:
        H=dict(s0=2.0,sA=1.3,sG=0.8,sFw=sFw,sFo=0.35,sFn=0.3,sigp=sig,sigc=sig*0.8)
        cases.append(make_case(H,phi,sig,8000+len(cases)))
for phi in [1.5,1.75,2.0]:
  for sig in [0.55,0.7]:
    for sFw in [0.6,1.0]:
      H=dict(s0=2.0,sA=1.3,sG=0.8,sFw=sFw,sFo=0.35,sFn=0.3,sigp=sig,sigc=sig*0.8)
      cases.append(make_case(H,phi,sig,9000+len(cases)))
for phi in [1.5,2.0,2.5]:
  for sig in [0.55,0.7]:
    for sFwCD in [0.5,0.75]:
      for seed in [0,1]:
        H=dict(s0=2.0,sA=1.3,sG=0.8,sFwC=sFwCD,sFwD=sFwCD,sFwH=1.0,sFo=0.35,sFn=0.3,sigp=sig,sigc=sig*0.8)
        cases.append(make_case(H,phi,sig,30000+len(cases),m2=True))
print('cases: %d  %.1f s'%(len(cases),time.time()-t00))
pickle.dump(cases,open('/work/cases_full.pkl','wb'))
def evalcase(c,coef):
    dirs=c['dirs']
    Cr=c['C2'].copy(); cr=c['c2']+coef[:,0]
    for k,d in enumerate(dirs): Cr=Cr+np.outer(coef[:,1+k],d)
    pn=pred(c['A2'],c['a2'],Cr,cr,c['Gt'])
    g1=gstats(pn,c['ph'],c['Yt']); g2=gstats(pn[c['hndx']],c['ph'][c['hndx']],c['Yt'][c['hndx']])
    return g1,g2
def loo_preds(fkey,lam):
    preds=[]
    for i,c in enumerate(cases):
        tr=[cases[k] for k in range(len(cases)) if k!=i]
        Xa=np.vstack([k[fkey] for k in tr]); Ya=np.vstack([k['co'] for k in tr])
        mu=Xa.mean(0); sdv=Xa.std(0)+1e-9
        Xas=(Xa-mu)/sdv
        W=np.linalg.solve(Xas.T@Xas+lam*np.eye(Xas.shape[1]),Xas.T@Ya)
        preds.append(((c[fkey]-mu)/sdv)@W)
    return preds
# collect predictions from several regressions
P={}
for fk in ['XA','XB']:
    for lam in [0.5,2.0]:
        P[(fk,lam)]=loo_preds(fk,lam)
for name,preds in P.items():
    npass=0; margins=[]
    for c,coef in zip(cases,preds):
        g1,g2=evalcase(c,coef)
        ok=(g1[1]>=-8)and(g2[1]>=-8); npass+=ok
        margins.append(min(g1[1],g2[1]))
    print('%s lam: pass %d/%d  worst margin %.2f  mean margin %.2f'%(name,npass,len(cases),min(margins),np.mean(margins)))
# blend
for lamset in [(('XA',0.5),('XA',2.0)),(('XB',0.5),('XB',2.0)),(('XA',0.5),('XB',0.5),('XA',2.0),('XB',2.0))]:
    preds=[np.mean([P[k][i] for k in lamset],axis=0) for i in range(len(cases))]
    npass=0; margins=[]
    for c,coef in zip(cases,preds):
        g1,g2=evalcase(c,coef)
        ok=(g1[1]>=-8)and(g2[1]>=-8); npass+=ok
        margins.append(min(g1[1],g2[1]))
    print('blend %s: pass %d/%d worst %.2f mean %.2f'%(str(lamset),npass,len(cases),min(margins),np.mean(margins)))
# boost grids on the 4-way blend
blend=[np.mean([P[k][i] for k in [('XA',0.5),('XB',0.5),('XA',2.0),('XB',2.0)]],axis=0) for i in range(len(cases))]
best=None
for fa in [0.9,1.0,1.1,1.2]:
  for fb in [0.9,1.0,1.1]:
    npass=0; margins=[]
    for c,coef0 in zip(cases,blend):
        coef=coef0.copy()
        coef[:,0]*=fa; coef[:,1:]*=fb
        g1,g2=evalcase(c,coef)
        ok=(g1[1]>=-8)and(g2[1]>=-8); npass+=ok
        margins.append(min(g1[1],g2[1]))
    print('boost fa=%.1f fb=%.1f: pass %d/%d worst %.2f mean %.2f'%(fa,fb,npass,len(cases),min(margins),np.mean(margins)))
print('total %.1f s'%(time.time()-t00))
