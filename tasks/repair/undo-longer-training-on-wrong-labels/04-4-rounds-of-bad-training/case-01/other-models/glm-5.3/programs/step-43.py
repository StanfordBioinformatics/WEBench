# WHY: Clean LOO validation with proper feature standardization: per-feature mean/std computed on
# the training rows only; ridge fit of standardized features -> 5-dir repair coefficients; evaluate
# exact gates on the held-out case.
import numpy as np, time, pickle
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from rep import CATG,BUL,HND,SUPC,SUPD,build_means,gen,init_head,fwd,train,pred
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])
def gstats(pn,ph,Y):
    d=(pn==Y).astype(float)-(ph==Y).astype(float)
    m=d.mean()*100; s=d.std(ddof=1); return m, m-1.96*s/np.sqrt(len(d))
def basis5(C2):
    dc=C2[0]-C2[SUPC].mean(0); e1=dc/np.linalg.norm(dc)
    dd=C2[11]-C2[SUPD].mean(0); dd=dd-(dd@e1)*e1; e2=dd/np.linalg.norm(dd)
    def orth(v,base):
        for b in base: v=v-(v@b)*b
        n=np.linalg.norm(v)
        return v/n if n>1e-9 else None
    vh=orth(C2[HND].mean(0)-C2.mean(0),[e1,e2])
    mc=orth(C2[CATG].mean(0)-C2.mean(0),[e1,e2,vh])
    md=orth(C2[BUL].mean(0)-C2.mean(0),[e1,e2,vh,mc])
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
t00=time.time()
cases=[]; idx=0
for phi in [1.0,1.25,1.5]:
  for sig in [0.25,0.4,0.55]:
    for sFw in [0.6,1.0]:
      for seed in [0,1]:
        idx+=1
        H=dict(s0=2.0,sA=1.3,sG=0.8,sFw=sFw,sFo=0.35,sFn=0.3,sigp=sig,sigc=sig*0.8)
        rng=np.random.default_rng(7000+idx)
        M=build_means(rng,H)*phi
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
        pair=lambda a,b: float(np.linalg.norm(C2[a]-C2[b]))
        obs=dict(tau_c=C2@dirs[0],tau_d=C2@dirs[1],
                 taux=[C2@d for d in dirs[2:]],
                 bd=c2-c2[HND].mean(), rown=np.linalg.norm(C2,axis=1),
                 refc=float(np.linalg.norm(C2[0]-C2[SUPC].mean(0))), refd=float(np.linalg.norm(C2[11]-C2[SUPD].mean(0))),
                 an=float(np.linalg.norm(a2)), tc=float(a2@np.sign(dirs[0])/128), td=float(a2@np.sign(dirs[1])/128),
                 P=float(np.mean([pair(a,b) for a,b in [(3,4),(3,8),(3,9),(4,8),(4,9),(8,9)]])),
                 Pc=float(np.mean([pair(0,j) for j in SUPC])), Pd=float(np.mean([pair(11,j) for j in SUPD])),
                 Sc=float(np.mean([pair(a,b) for a,b in [(5,7),(5,10),(7,10)]])),
                 Sd=float(np.mean([pair(a,b) for a,b in [(1,2),(1,6),(2,6)]])))
        Xc=np.stack([feats(obs,j,nd) for j in range(12)])
        cases.append(dict(hacc=hacc,obs=obs,co=co,dirs=dirs,nd=nd,C2=C2,c2=c2,A2=A2,a2=a2,Gt=Gt,Yt=Yt,ph=ph,hndx=hndx,X=Xc,phi=phi,sig=sig,sFw=sFw))
print('battery: %d cases %.1f s'%(len(cases),time.time()-t00))
npass=0; fails=[]
for i,c in enumerate(cases):
    mask=np.array([True]*len(cases)); mask[i]=False
    tr=[cases[k] for k in range(len(cases)) if mask[k]]
    Xa=np.vstack([k['X'] for k in tr]); Ya=np.vstack([k['co'] for k in tr])
    mu=Xa.mean(0); sd=Xa.std(0)+1e-9
    Xa_s=(Xa-mu)/sd
    lam=1.0
    A_=Xa_s.T@Xa_s+lam*np.eye(Xa_s.shape[1])
    W=np.linalg.solve(A_,Xa_s.T@Ya)   # (nf, 1+nd)
    Xc_s=(c['X']-mu)/sd
    coefp=Xc_s@W
    dirs=c['dirs']
    Cr=c['C2'].copy(); cr=c['c2']+coefp[:,0]
    for k,d in enumerate(dirs): Cr=Cr+np.outer(coefp[:,1+k],d)
    pn=pred(c['A2'],c['a2'],Cr,cr,c['Gt'])
    g1=gstats(pn,c['ph'],c['Yt']); g2=gstats(pn[c['hndx']],c['ph'][c['hndx']],c['Yt'][c['hndx']])
    ok=(g1[1]>=-8)and(g2[1]>=-8); npass+=ok
    if not ok: fails.append((i,round(g1[0],1),round(g1[1],1),round(g2[0],1),round(g2[1],1),round(c['hacc'],2)))
    print('case%02d phi%.2f sig%.2f sfw%.1f hacc=%.2f nd=%d: g1 %6.2f (%6.2f) g2 %6.2f (%6.2f) %s'%(i,c['phi'],c['sig'],c['sFw'],c['hacc'],c['nd'],g1[0],g1[1],g2[0],g2[1],'PASS' if ok else 'FAIL'))
print('\nLOO PASS: %d/%d'%(npass,len(cases)))
print('fails:',fails)
# save full W-fit info for the real net: fit on ALL cases (needed later)
tr=cases
Xa=np.vstack([k['X'] for k in tr]); Ya=np.vstack([k['co'] for k in tr])
mu=Xa.mean(0); sd=Xa.std(0)+1e-9
W=np.linalg.solve((Xa-mu).T@(Xa-mu)/np.outer(sd,sd)+1.0*np.eye(Xa.shape[1]), ((Xa-mu)/sd).T@Ya)
pickle.dump(dict(W=W,mu=mu,sd=sd),open('/work/Wfit.pkl','wb'))
print('W fitted on all cases, saved.')
print('total %.1f s'%(time.time()-t00))
