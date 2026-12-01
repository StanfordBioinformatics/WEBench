# WHY: Fresh hold-out: generate 14 NEW real-like surrogate cases (unseen seeds), evaluate the
# focused-fit prediction (as will be applied to the real net) with exact gates; also test an
# ensemble over lambdas/feature-sets. This is the final out-of-sample confidence check.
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
def featsA(obs,j,nd):
    g=grpind(j); cat=g[0]+g[1]; dog=g[3]+g[4]
    f=[1.0, obs['tau_c'][j], obs['tau_d'][j], obs['bd'][j], obs['rown'][j],
       g[0],g[1],g[2],g[3],g[4],
       obs['tau_c'][j]*cat, obs['tau_d'][j]*dog, obs['bd'][j]*cat, obs['bd'][j]*dog,
       obs['refc'], obs['refd'], obs['an'], obs['rown'].mean(), obs['tc'], obs['td'],
       obs['P'], obs['Pc'], obs['Pd'], obs['Sc'], obs['Sd']]
    for k in range(2,nd): f.append(obs['taux'][k-2][j])
    return np.array(f)
def evalcase(c,coef):
    dirs=c['dirs']
    Cr=c['C2'].copy(); cr=c['c2']+coef[:,0]
    for k,d in enumerate(dirs): Cr=Cr+np.outer(coef[:,1+k],d)
    pn=pred(c['A2'],c['a2'],Cr,cr,c['Gt'])
    g1=gstats(pn,c['ph'],c['Yt']); g2=gstats(pn[c['hndx']],c['ph'][c['hndx']],c['Yt'][c['hndx']])
    return g1,g2
t00=time.time()
foc=pickle.load(open('/work/focused.pkl','rb'))
# fits from the focused battery
def fitW(cs,lam):
    Xa=np.vstack([k['XA'] for k in cs]); Ya=np.vstack([k['co'] for k in cs])
    mu=Xa.mean(0); sdv=Xa.std(0)+1e-9
    Xas=(Xa-mu)/sdv
    return np.linalg.solve(Xas.T@Xas+lam*np.eye(Xas.shape[1]),Xas.T@Ya),mu,sdv
fits={}
for lam in [0.3,1.0,3.0]:
    fits[('A',lam)]=fitW(foc,lam)
# fresh hold-out cases
rng0=np.random.default_rng(4242)
fresh=[]; tries=0
while len(fresh)<14 and tries<60:
    tries+=1
    phi=float(rng0.choice([1.5,2.0,2.5,3.0])); sig=float(rng0.choice([0.5,0.6,0.7,0.8]))
    sFwC=float(rng0.choice([0.4,0.5,0.6])); sFwD=float(rng0.choice([0.4,0.5,0.6]))
    sFwH=float(rng0.choice([0.9,1.0,1.2])); sA=float(rng0.choice([1.0,1.3,1.6]))
    H=dict(s0=2.0,sA=sA,sG=0.8,sFwC=sFwC,sFwD=sFwD,sFwH=sFwH,sFo=0.35,sFn=0.3,sigp=sig,sigc=sig*0.8)
    rng=np.random.default_rng(90000+tries)
    M=build_means2(rng,H)*phi
    H2=dict(H); H2['sigp']=sig*phi; H2['sigc']=sig*0.8*phi
    G,Y=gen(rng,M,H2,True); Gt,Yt=gen(rng,M,H2,False)
    hndx=np.isin(Yt,HND)
    Ah,ah,Ch,ch=init_head(rng)
    Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,int(rng0.choice([1000,1200,1500])),2e-3,5e-4,onecycle=True)
    A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
    ph=pred(Ah,ah,Ch,ch,Gt)
    dirs=basis5(C2); nd=len(dirs)
    obs=obs_of(C2,c2,a2,dirs)
    if not(1.0<=obs['refc']<=1.45 and 0.9<=obs['rown'].mean()<=1.3 and 0.55<=obs['an']<=0.95
           and 0.85<=obs['Pc']/obs['P']<=1.15 and 0.7<=obs['Sc']/obs['P']<=1.0):
        continue
    XA=np.stack([featsA(obs,j,nd) for j in range(12)])
    fresh.append(dict(hacc=(ph==Yt).mean(),obs=obs,dirs=dirs,nd=nd,C2=C2,c2=c2,A2=A2,a2=a2,Gt=Gt,Yt=Yt,ph=ph,hndx=hndx,XA=XA))
print('fresh hold-out: %d cases (%d tries), %.1f s'%(len(fresh),tries,time.time()-t00))
for name in [('A',0.3),('A',1.0),('A',3.0)]:
    W,mu,sdv=fits[name]
    npass=0; margins=[]
    for c in fresh:
        coef=((c['XA']-mu)/sdv)@W
        g1,g2=evalcase(c,coef)
        ok=(g1[1]>=-8)and(g2[1]>=-8); npass+=ok; margins.append(min(g1[1],g2[1]))
    print('fit %s: fresh PASS %d/%d mean margin %.2f worst %.2f'%(str(name),npass,len(fresh),np.mean(margins),min(margins)))
# ensemble of the three
W,mu,sdv=fits[('A',1.0)]
npass=0; margins=[]
for c in fresh:
    coefs=[((c['XA']-mu)/sdv)@W]
    for nm in [('A',0.3),('A',3.0)]:
        Wx,mx,sx=fits[nm]; coefs.append(((c['XA']-mx)/sx)@Wx)
    coef=np.mean(coefs,axis=0)
    g1,g2=evalcase(c,coef)
    ok=(g1[1]>=-8)and(g2[1]>=-8); npass+=ok; margins.append(min(g1[1],g2[1]))
print('ensemble: fresh PASS %d/%d mean margin %.2f worst %.2f'%(npass,len(fresh),np.mean(margins),min(margins)))
print('fresh hacc:',[round(c['hacc'],2) for c in fresh])
print('total %.1f s'%(time.time()-t00))
