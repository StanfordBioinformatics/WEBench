# WHY: End-to-end LOO validation: regenerate the 36-config battery (same seeds), fit the
# observable->coefficient regression on all configs except one, apply the PREDICTED F2 repair to
# the held-out config, and compute exact gate statistics vs the healthy net. This measures the
# true pass rate of the final formula before applying it to the real net.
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
def grpind(j):
    return (float(j==0), float(j in SUPC), float(j in HND), float(j in SUPD), float(j==11))
def feats(obs,j):
    tc=obs['tau_c']; td=obs['tau_d']; bd=obs['bd']
    g0,gs,gh,gd,g11=grpind(j)
    cat=g0+gs; dog=gd+g11
    return np.array([1.0, tc[j], td[j], bd[j], g0, gs, gh, gd, g11,
                     tc[j]*cat, td[j]*dog,
                     obs['refc'], obs['an'], obs['rown'].mean(), obs['Pc'], obs['P']])
def obs_of(C2,c2,a2,dirs3):
    pair=lambda a,b: float(np.linalg.norm(C2[a]-C2[b]))
    return dict(refc=float(np.linalg.norm(C2[0]-C2[SUPC].mean(0))),
                refd=float(np.linalg.norm(C2[11]-C2[SUPD].mean(0))),
                rown=np.linalg.norm(C2,axis=1), an=float(np.linalg.norm(a2)),
                tc=float(a2@np.sign(dirs3[0])/128), td=float(a2@np.sign(dirs3[1])/128),
                tau_c=C2@dirs3[0], tau_d=C2@dirs3[1], tau_h=C2@dirs3[2],
                bd=c2-c2[HND].mean(),
                P=float(np.mean([pair(a,b) for a,b in [(3,4),(3,8),(3,9),(4,8),(4,9),(8,9)]])),
                Pc=float(np.mean([pair(0,j) for j in SUPC])),
                Pd=float(np.mean([pair(11,j) for j in SUPD])),
                Sc=float(np.mean([pair(a,b) for a,b in [(5,7),(5,10),(7,10)]])),
                Sd=float(np.mean([pair(a,b) for a,b in [(1,2),(1,6),(2,6)]])))
t00=time.time()
cases=[]
idx=0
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
        dirs3=basis(C2,3)
        _,hd=fwd(A2,a2,C2,c2,Gt); _,hh=fwd(Ah,ah,Ch,ch,Gt)
        Lh=hh@Ch.T+ch; L2=hd@C2.T+c2
        Xs=np.stack([np.ones(len(hd))]+[hd@d for d in dirs3],1)
        co=np.zeros((12,4))
        for j in range(12): co[j]=np.linalg.lstsq(Xs,Lh[:,j]-L2[:,j],rcond=None)[0]
        obs=obs_of(C2,c2,a2,dirs3)
        Xcase=np.stack([feats(obs,j) for j in range(12)])
        cases.append(dict(phi=phi,sig=sig,sFw=sFw,hacc=hacc,obs=obs,co=co,dirs=dirs3,
                          C2=C2,c2=c2,A2=A2,a2=a2,Gt=Gt,Yt=Yt,ph=ph,X=Xcase))
print('battery regenerated: %d cases, %.1f s'%(len(cases),time.time()-t00))
# LOO: fit W on all but case i, predict repair, evaluate gates
npass=0; nfail=[]
for i,c in enumerate(cases):
    mask=np.array([True]*len(cases)); mask[i]=False
    Xa=np.vstack([cases[k]['X'] for k in range(len(cases)) if mask[k]])
    Ya=np.vstack([cases[k]['co'] for k in range(len(cases)) if mask[k]])
    W=np.linalg.lstsq(Xa,Ya,rcond=None)[0]   # (16,4)
    coefp=c['X']@W   # (12,4) predicted
    dirs=c['dirs']
    Cr=c['C2']+np.outer(coefp[:,1],dirs[0])+np.outer(coefp[:,2],dirs[1])+np.outer(coefp[:,3],dirs[2])
    cr=c['c2']+coefp[:,0]
    pn=pred(c['A2'],c['a2'],Cr,cr,c['Gt'])
    g1=gstats(pn,c['ph'],c['Yt']); g2=gstats(pn[hndx],c['ph'][hndx],c['Yt'][hndx])
    ok=(g1[1]>=-8) and (g2[1]>=-8)
    npass+=ok
    if not ok: nfail.append((i,c['phi'],c['sig'],c['sFw'],round(g1[0],1),round(g1[1],1),round(g2[0],1),round(g2[1],1),round(c['hacc'],2)))
    print('case%02d phi%.2f sig%.2f hacc=%.2f: g1 %6.2f (%6.2f) g2 %6.2f (%6.2f) %s'%(i,c['phi'],c['sig'],c['hacc'],g1[0],g1[1],g2[0],g2[1],'PASS' if ok else 'FAIL'))
print('\nLOO PASS: %d/%d'%(npass,len(cases)))
print('failures:',nfail)
pickle.dump([{'X':c['X'],'co':c['co'],'obs':{k:v for k,v in c['obs'].items() if k!='rown'},'hacc':c['hacc'],'phi':c['phi'],'sig':c['sig'],'sFw':c['sFw']} for c in cases],open('/work/loo.pkl','wb'))
print('total %.1f s'%(time.time()-t00))
