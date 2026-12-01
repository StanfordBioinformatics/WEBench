# WHY: Pooled calibration study: run many surrogate configs spanning difficulty (hacc ~0.3-0.8),
# compute oracle F1 coefficients (a_j,b_j,c_j) for directions e1,e2 (orthogonalized group contrasts),
# plus damaged-weight features (tau_c, tau_d, bias deltas, group indicators, global scale proxies).
# Fit pooled ridge maps features->coefficients, then leave-one-config-out validate at the GATE level.
import numpy as np, time, pickle
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from rep import CATG,BUL,HND,SUPC,SUPD,build_means,gen,init_head,fwd,train,pred
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])
def gstats(pn,ph,Y):
    d=(pn==Y).astype(float)-(ph==Y).astype(float)
    m=d.mean()*100; s=d.std(ddof=1); return m, m-1.96*s/np.sqrt(len(d))
def dirs(C2):
    dc=C2[0]-C2[SUPC].mean(0); e1=dc/np.linalg.norm(dc)
    dd=C2[11]-C2[SUPD].mean(0); dd=dd-(dd@e1)*e1; e2=dd/np.linalg.norm(dd)
    return e1,e2
t00=time.time()
def run_case(H,steps,seed):
    rng=np.random.default_rng(seed)
    M=build_means(rng,H)
    G,Y=gen(rng,M,H,True); Gt,Yt=gen(rng,M,H,False)
    Ah,ah,Ch,ch=init_head(rng)
    Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,steps,2e-3,5e-4,onecycle=True)
    A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
    ph=pred(Ah,ah,Ch,ch,Gt); hacc=(ph==Yt).mean()
    e1,e2=dirs(C2)
    _,hd=fwd(A2,a2,C2,c2,Gt); _,hh=fwd(Ah,ah,Ch,ch,Gt)
    Lh=hh@Ch.T+ch; L2=hd@C2.T+c2
    Xs=np.stack([np.ones(len(hd)),hd@e1,hd@e2],1)
    coef=np.zeros((12,3))
    for j in range(12): coef[j]=np.linalg.lstsq(Xs,Lh[:,j]-L2[:,j],rcond=None)[0]
    return dict(hacc=hacc,coef=coef,e1=e1,e2=e2,C2=C2,c2=c2,A2=A2,a2=a2,Gt=Gt,Yt=Yt,ph=ph,
                refc=np.linalg.norm(C2[0]-C2[SUPC].mean(0)),refd=np.linalg.norm(C2[11]-C2[SUPD].mean(0)),
                rown=np.linalg.norm(C2,axis=1).mean(),an=np.linalg.norm(a2),
                tc=a2@np.sign(e1)/128,td=a2@np.sign(e2)/128,
                tau_c=C2@e1,tau_d=C2@e2,bd=c2-c2[HND].mean())
# battery of configs (difficulty span)
CF=[]
for sig,sG,sFw,s0,steps in [(0.45,0.9,0.5,2.0,1000),(0.6,0.9,0.5,2.0,1000),(0.35,0.9,0.5,2.0,1000),
                            (0.5,0.7,0.5,1.8,1500),(0.3,0.7,0.9,2.2,1000),(0.4,1.1,0.7,2.0,1500),
                            (0.25,0.9,0.9,2.2,800),(0.55,1.1,0.7,2.0,1000)]:
    CF.append((dict(s0=s0,sA=1.3,sG=sG,sFw=sFw,sFo=0.35,sFn=0.3,sigp=sig,sigc=sig*0.8),steps))
cases=[]
for ci,(H,steps) in enumerate(CF):
    for seed in [0,1]:
        D=run_case(H,steps,seed)
        cases.append(D)
        print('cfg%d s%d hacc=%.2f refc=%.2f rown=%.2f ratio=%.2f tc=%.3f'%(ci,seed,D['hacc'],D['refc'],D['rown'],D['refc']/D['rown'],D['tc']))
        print('   coef a:',D['coef'][:,0].round(2)); print('   coef b:',D['coef'][:,1].round(2)); print('   coef c:',D['coef'][:,2].round(2))
pickle.dump([{k:v for k,v in D.items() if k not in ('e1','e2')} for D in cases],open('/work/cases_features.pkl','wb'))
# pooled regression: features per class
grp=np.zeros(12)  # 0 anchor cat,1 sup cat,2 hound,3 sup dog,4 anchor dog
for j in range(12):
    grp[j]= 0 if j==0 else (1 if j in SUPC else (2 if j in HND else (3 if j in SUPD else 4)))
def feat(D,j):
    g=grp[j]
    return np.array([1.0,D['tau_c'][j],D['tau_d'][j],D['bd'][j],float(g==0),float(g==1),float(g==2),float(g==3),float(g==4),
                     D['tau_c'][j]*float(g in (0,1)),D['tau_d'][j]*float(g in (3,4))])
X=[];YA=[];YB=[];YC=[];META=[]
for ci,D in enumerate(cases):
    for j in range(12):
        X.append(feat(D,j)); YA.append(D['coef'][j,0]); YB.append(D['coef'][j,1]); YC.append(D['coef'][j,2]); META.append((ci,j))
X=np.array(X);YA=np.array(YA);YB=np.array(YB);YC=np.array(YC)
for name,Y in [('a',YA),('b',YB),('c',YC)]:
    w,*_=np.linalg.lstsq(X,Y,rcond=None)
    res=Y-X@w
    print('\nREG %s: rms resid=%.3f  R2=%.3f'%(name,np.sqrt((res**2).mean()),1-(res**2).sum()/((Y-Y.mean())**2).sum()))
    print('  w:',w.round(3))
# LOO validation at gate level
def repair_from_coefs(D,coef):
    C2r=D['C2']+np.outer(coef[:,1],D['e1'])+np.outer(coef[:,2],D['e2'])
    return C2r, D['c2']+coef[:,0]
print('\nLOO validation (fit on other configs, apply to this one):')
npass=0
for ci,D in enumerate(cases):
    mask=np.array([m[0]!=ci for m in META])
    Xa,Ya=X[mask],np.array(YA)[mask]; Xb,Yb=X[mask],np.array(YB)[mask]; Xc,Yc=X[mask],np.array(YC)[mask]
    wa=np.linalg.lstsq(Xa,Ya,rcond=None)[0]; wb=np.linalg.lstsq(Xb,Yb,rcond=None)[0]; wc=np.linalg.lstsq(Xc,Yc,rcond=None)[0]
    coef=np.zeros((12,3))
    for j in range(12):
        f=feat(D,j)
        coef[j]=[f@wa,f@wb,f@wc]
    C2r,c2r=repair_from_coefs(D,coef)
    pn=pred(D['A2'],D['a2'],C2r,c2r,D['Gt'])
    g1=gstats(pn,D['ph'],D['Yt']); hndx=np.isin(D['Yt'],HND); g2=gstats(pn[hndx],D['ph'][hndx],D['Yt'][hndx])
    ok=(g1[1]>=-8)&(g2[1]>=-8)
    npass+=ok
    print(' cfg%ds%d hacc=%.2f: LOO g1 %6.2f (%6.2f) g2 %6.2f (%6.2f) %s'%(ci//2,ci%2,D['hacc'],g1[0],g1[1],g2[0],g2[1],'PASS' if ok else 'FAIL'))
print('LOO pass rate: %d/%d'%(npass,len(cases)))
print('total %.1f s'%(time.time()-t00))
