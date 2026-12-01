# WHY: Definitive surrogate study with CORRECT gate statistics: realistic feature geometry
# (strong group structure, weak within-group breed directions = look-alike breeds, healthy acc ~85-95%),
# exact stated fine-tune, then a sweep of fc2-only repair variants (equalization level T, bias handling,
# anchor extrapolation). Reports g1/g2 with proper 95% intervals, per-breed accuracy, hound steals.
import numpy as np, time
np.set_printoptions(precision=3, suppress=True, linewidth=200)
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
CATG=[0,5,7,10]; BUL=[1,2,6,11]; HND=[3,4,8,9]; SUPC=[5,7,10]; SUPD=[1,2,6]
fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])

def build_means(rng,H):
    U=np.linalg.qr(rng.standard_normal((128,20)))[0][:,:20]
    u0,uA=U[:,0],U[:,1]
    uG={0:U[:,2],1:U[:,3],2:U[:,4]}
    grp={b:(0 if b in CATG else (1 if b in HND else 2)) for b in range(12)}
    M=np.zeros((12,128))
    for b in range(12):
        M[b]=H['s0']*u0+H['sA']*(1 if grp[b]==0 else -1)*uA+H['sG']*uG[grp[b]]
        M[b]+=H['sFw']*U[:,6+b]              # weak within-group breed direction (look-alikes)
        M[b]+=H['sFo']*U[:,18+(b%2)]         # other structure
    return M
def gen(rng,M,H,tr):
    Gs=[];Ys=[]
    for b in range(12):
        n=(123 if b==11 else 130) if tr else (68 if b==11 else 70)
        reps=4 if tr else 1
        for i in range(n*reps):
            base=M[b]+H['sigp']*rng.standard_normal(128)
            Gs.append(np.maximum(base+H['sigc']*rng.standard_normal(128),0)); Ys.append(b)
    return np.stack(Gs),np.array(Ys)
def init_head(rng):
    b=1/np.sqrt(128)
    return (rng.uniform(-b,b,(128,128)),rng.uniform(-b,b,128),rng.uniform(-b,b,(12,128)),rng.uniform(-b,b,12))
def fwd(A,a,C,c,G,mg=None,mh=None):
    g=G if mg is None else G*mg/0.7
    h=np.maximum(g@A.T+a,0)
    if mh is not None: h=h*mh/0.7
    return h@C.T+c,h
def train(A0,a0,C0,c0,G,Y,rng,steps,lr0,wd,labels=None,onecycle=False):
    A=A0.copy();a=a0.copy();C=C0.copy();c=c0.copy()
    PP={0:A,1:a,2:C,3:c}; N=len(G)
    Gst={k:(np.zeros_like(PP[k]),np.zeros_like(PP[k])) for k in [0,1,2,3]}
    t=0; nb=int(np.ceil(N/64)); eps=int(np.ceil(steps/nb))+2
    for ep in range(eps):
        perm=rng.permutation(N)
        for st in range(0,N,64):
            if t>=steps: break
            idx=perm[st:st+64]; Gb=G[idx]; yb=Y[idx]
            lab=yb if labels is None else labels[yb]
            T2=np.eye(12)[lab]
            mg=(rng.random((len(idx),128))<0.7); mh=(rng.random((len(idx),128))<0.7)
            L,h=fwd(A,a,C,c,Gb,mg,mh); L-=L.max(1,keepdims=True)
            pr=np.exp(L); pr/=pr.sum(1,keepdims=True)
            d=(pr-T2)/len(idx)
            gC=d.T@h; gc=d.sum(0)
            back=(d@C)*(h>0)*mh/0.7
            ga=back.sum(0); gA=back.T@(Gb*mg/0.7)
            lr=lr0
            if onecycle:
                fr=t/steps
                lr=lr0*(min(1,fr/0.3))*(0.5*(1+np.cos(np.pi*max(0,fr-0.3)/0.7)))*0.95+lr0*0.05
            for k in [0,1,2,3]:
                m,v=Gst[k]; grad=[gA,ga,gC,gc][k]
                m[:]=0.9*m+0.1*grad; v[:]=0.999*v+0.001*grad*grad
                mh_=m/(1-0.9**(t+1)); vh=v/(1-0.999**(t+1))
                PP[k]-=lr*(mh_/(np.sqrt(vh)+1e-8)+wd*PP[k])
            t+=1
        if t>=steps: break
    return A,a,C,c
def pred(A,a,C,c,G):
    L,_=fwd(A,a,C,c,G); return L.argmax(1)
def gate(pn,ph,Y):
    d=(pn==Y).astype(float)-(ph==Y).astype(float)
    m=d.mean()*100; s=d.std(ddof=1); return m, m-1.96*s/np.sqrt(len(d))
def rep(tag,A,a,C,c,ph,Gt,Yt):
    pn=pred(A,a,C,c,Gt)
    g1=gate(pn,ph,Yt); hnd=np.isin(Yt,HND); g2=gate(pn[hnd],ph[hnd],Yt[hnd])
    pb=[int(round((pn[Yt==b]==b).mean()*100)) for b in range(12)]
    steal=int(((pn!=Yt)&hnd&ph).sum()); anch=int(((pn!=Yt)&np.isin(Yt,[0,11])&ph).sum())
    print('%-30s g1 %7.2f (%7.2f) g2 %6.2f (%6.2f) stealH=%d anchLoss=%d pb %s'%(tag,g1[0],g1[1],g2[0],g2[1],steal,anch,pb))
    return g1[0],g2[0]

t00=time.time()
GEOM=[('g1',dict(s0=2.0,sA=1.5,sG=1.0,sFw=0.5,sFo=0.3,sigp=0.35,sigc=0.3)),
      ('g2',dict(s0=2.0,sA=1.5,sG=1.0,sFw=0.35,sFo=0.3,sigp=0.45,sigc=0.4)),
      ('g3',dict(s0=1.8,sA=1.2,sG=0.9,sFw=0.6,sFo=0.4,sigp=0.5,sigc=0.45))]
for gname,H in GEOM:
  for seed in [0,1,2]:
    rng=np.random.default_rng(seed)
    M=build_means(rng,H); G,Y=gen(rng,M,H,True); Gt,Yt=gen(rng,M,H,False)
    Ah,ah,Ch,ch=init_head(rng)
    Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,1200,2e-3,5e-4,onecycle=True)
    A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
    ph=pred(Ah,ah,Ch,ch,Gt)
    hpb=[int(round((ph[Yt==b]==b).mean()*100)) for b in range(12)]
    print('\n### %s seed%d healthy=%.3f pb %s'%(gname,seed,(ph==Yt).mean(),hpb))
    rep('damaged',A2,a2,C2,c2,ph,Gt,Yt)
    # damaged observables
    dcat=C2[0]-C2[SUPC].mean(0); refc=np.linalg.norm(dcat); ucat=dcat/refc
    ddog=C2[11]-C2[SUPD].mean(0); refd=np.linalg.norm(ddog); udog=ddog/refd
    print('  refc=%.2f refd=%.2f (real 1.19/1.25)  bias deltas %s'%(refc,refd,(c2-c2[HND].mean()).round(3)))
    # repair sweep
    for dl in [-0.5,-0.25,0.0,0.25]:
      for bopt in ['keep','ctrl','anch']:
        for gam in [0.0,0.3]:
            Cr=C2.copy(); cr=c2.copy()
            for grp,sup,anc,u,ref in [(CATG,SUPC,0,ucat,refc),(BUL,SUPD,11,udog,refd)]:
                tau=Cr@u; T=tau[anc]+dl*ref
                for j in sup: Cr[j]+=(T-tau[j])*u
                if gam>0:
                    Cbar=Cr[sup].mean(0)
                    Cr[anc]=(Cr[anc]-gam*Cbar)/(1-gam)
                if bopt=='ctrl': cr[sup]=cr[HND].mean()
                elif bopt=='anch': cr[sup]=cr[anc]
            rep('dl=%.2f b=%s g=%.1f'%(dl,bopt,gam),A2,a2,Cr,cr,ph,Gt,Yt)
print('total %.1f s'%(time.time()-t00))
