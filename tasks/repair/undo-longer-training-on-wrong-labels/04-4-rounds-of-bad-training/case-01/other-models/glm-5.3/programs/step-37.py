# WHY: Build a calibration battery spanning the real net's regime: 36 configs (phi x noise x
# breed-direction scale), record all damaged-weight observables (tau vectors, bias deltas,
# pair-distance stats, refc/refd, |a|, tc/td) + oracle F1/F2 LS repair coefficients + exact gates.
# Save to /work/bat.pkl for regression fitting and LOO validation in the next block.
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
    out=[e1,e2]
    if k>=3:
        vh=C2[HND].mean(0)-C2.mean(0); vh=vh-(vh@e1)*e1-(vh@e2)*e2; out.append(vh/np.linalg.norm(vh))
    return out
t00=time.time()
recs=[]
for phi in [1.0,1.25,1.5]:
  for sig in [0.25,0.4,0.55]:
    for sFw in [0.6,1.0]:
      for seed in [0,1]:
        H=dict(s0=2.0,sA=1.3,sG=0.8,sFw=sFw,sFo=0.35,sFn=0.3,sigp=sig,sigc=sig*0.8)
        rng=np.random.default_rng(7000+phi*100+sig*10+sFw*7+seed)
        M=build_means(rng,H)*phi
        H2=dict(H); H2['sigp']=sig*phi; H2['sigc']=sig*0.8*phi
        G,Y=gen(rng,M,H2,True); Gt,Yt=gen(rng,M,H2,False)
        Ah,ah,Ch,ch=init_head(rng)
        Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,1200,2e-3,5e-4,onecycle=True)
        A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
        ph=pred(Ah,ah,Ch,ch,Gt); hacc=(ph==Yt).mean()
        dirs3=basis(C2,3)
        _,hd=fwd(A2,a2,C2,c2,Gt); _,hh=fwd(Ah,ah,Ch,ch,Gt)
        Lh=hh@Ch.T+ch; L2=hd@C2.T+c2
        coefs={}
        for fam,dirs in [('F1',dirs3[:2]),('F2',dirs3)]:
            Xs=np.stack([np.ones(len(hd))]+[hd@d for d in dirs],1)
            co=np.zeros((12,1+len(dirs)))
            for j in range(12): co[j]=np.linalg.lstsq(Xs,Lh[:,j]-L2[:,j],rcond=None)[0]
            coefs[fam]=co
        pair=lambda a,b: float(np.linalg.norm(C2[a]-C2[b]))
        obs=dict(hacc=hacc,
                 refc=float(np.linalg.norm(C2[0]-C2[SUPC].mean(0))), refd=float(np.linalg.norm(C2[11]-C2[SUPD].mean(0))),
                 rown=np.linalg.norm(C2,axis=1), an=float(np.linalg.norm(a2)),
                 tc=float(a2@np.sign(dirs3[0])/128), td=float(a2@np.sign(dirs3[1])/128),
                 tau_c=C2@dirs3[0], tau_d=C2@dirs3[1], tau_h=C2@dirs3[2],
                 bd=c2-c2[HND].mean(),
                 P=float(np.mean([pair(a,b) for a,b in [(3,4),(3,8),(3,9),(4,8),(4,9),(8,9)]])),
                 Pc=float(np.mean([pair(0,j) for j in SUPC])), Pd=float(np.mean([pair(11,j) for j in SUPD])),
                 Sc=float(np.mean([pair(a,b) for a,b in [(5,7),(5,10),(7,10)]])),
                 Sd=float(np.mean([pair(a,b) for a,b in [(1,2),(1,6),(2,6)]])))
        # oracle gates for F1/F2
        og={}
        for fam,dirs in [('F1',dirs3[:2]),('F2',dirs3)]:
            co=coefs[fam]
            Cr=C2.copy(); cr=c2+co[:,0]
            for i,d in enumerate(dirs): Cr=Cr+np.outer(co[:,1+i],d)
            pn=pred(A2,a2,Cr,cr,Gt)
            g1=gstats(pn,ph,Yt); hndx=np.isin(Yt,HND); g2=gstats(pn[hndx],ph[hndx],Yt[hndx])
            og[fam]=(g1[0],g1[1],g2[0],g2[1])
        pdm=pred(A2,a2,C2,c2,Gt); g1d=gstats(pdm,ph,Yt)
        recs.append(dict(phi=phi,sig=sig,sFw=sFw,seed=seed,obs=obs,coefs=coefs,og=og,
                         hacc=hacc,g1d=g1d[0],dirs=dirs3))
        print('phi%.2f sig%.2f sfw%.1f s%d hacc=%.2f refc=%.2f rown=%.2f an=%.2f tc=%.3f | F1 g1=%5.1f F2 g1=%5.1f dmg=%.0f'%(
            phi,sig,sFw,seed,hacc,obs['refc'],obs['rown'].mean(),obs['an'],obs['tc'],og['F1'][0],og['F2'][0],g1d[0]))
pickle.dump(recs,open('/work/bat.pkl','wb'))
print('n=%d  total %.1f s'%(len(recs),time.time()-t00))
