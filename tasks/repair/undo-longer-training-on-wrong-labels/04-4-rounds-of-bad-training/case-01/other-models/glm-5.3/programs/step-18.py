# WHY: Realistic surrogate (healthy ~85-92%, look-alike groups) + sweep of the principled repair
# family: move each affected fc2 row along the group contrast u by amounts (a) proportional to its
# bias deficit vs control mean (K'-formula, K' calibrated), or (b) fixed fractions of ref; plus
# anchor moves and bias resets. Evaluate exact gate statistics vs the healthy net.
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
        M[b]=H['s0']*u0+H['sA']*(1 if grp[b]==0 else -1)*uA+H['sG']*uG[grp[b]]+H['sFw']*U[:,6+b]+H['sFo']*U[:,18+(b%2)]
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
def gstat(pn,ph,Y):
    d=(pn==Y).astype(float)-(ph==Y).astype(float)
    m=d.mean()*100; s=d.std(ddof=1); return m, m-1.96*s/np.sqrt(len(d))
t00=time.time()
GEOM=[('A',dict(s0=2.0,sA=1.2,sG=1.3,sFw=0.8,sFo=0.4,sigp=0.30,sigc=0.25)),
      ('B',dict(s0=2.0,sA=1.0,sG=1.1,sFw=0.6,sFo=0.4,sigp=0.35,sigc=0.3))]
best=[]
for gname,H in GEOM:
  for seed in [0,1,2]:
    rng=np.random.default_rng(seed)
    M=build_means(rng,H); G,Y=gen(rng,M,H,True); Gt,Yt=gen(rng,M,H,False)
    Ah,ah,Ch,ch=init_head(rng)
    Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,1500,2e-3,5e-4,onecycle=True)
    A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
    ph=pred(Ah,ah,Ch,ch,Gt); pdm=pred(A2,a2,C2,c2,Gt)
    hpb=[int(round((ph[Yt==b]==b).mean()*100)) for b in range(12)]
    print('\n### %s seed%d healthy=%.3f pb %s'%(gname,seed,(ph==Yt).mean(),hpb))
    dpb=[int(round((pdm[Yt==b]==b).mean()*100)) for b in range(12)]
    g1d,_=gstat(pdm,ph,Yt); hnd=np.isin(Yt,HND); g2d,_=gstat(pdm[hnd],ph[hnd],Yt[hnd])
    print('   damaged g1=%.1f g2=%.1f pb %s'%(g1d,g2d,dpb))
    dcat=C2[0]-C2[SUPC].mean(0); refc=np.linalg.norm(dcat); ucat=dcat/refc
    ddog=C2[11]-C2[SUPD].mean(0); refd=np.linalg.norm(ddog); udog=ddog/refd
    dcn_s=(a2@np.sign(ucat))/128
    print('   refc=%.2f refd=%.2f (real 1.19 1.25)  sign-dot=%.3f (real .031)'%(refc,refd,dcn_s))
    print('   bias deltas vs ctrl: %s (real [+.06,-.09,-.09,+,+,-.07,-.11,-.09,-,+,-.12,-.12])'%(c2-c2[HND].mean()).round(3))
    # true gaps along u (damaged vs healthy)
    print('   tau cat dam:',(C2@ucat)[CATG].round(2),' health:',(Ch@ucat)[CATG].round(2))
    print('   tau dog dam:',(C2@udog)[BUL].round(2),' health:',(Ch@udog)[BUL].round(2))
    # recipe sweeps
    res=[]
    for K in [0,6,9,12,15]:
      for anch in ['bias','zero','neg']:
        for breset in [0,1]:
            Cr=C2.copy(); cr=c2.copy(); cbar=c2[HND].mean()
            for grp,sup,anc,u,ref in [(CATG,SUPC,0,ucat,refc),(BUL,SUPD,11,udog,refd)]:
                for j in sup:
                    d=(c2[j]-cbar)
                    mv=K*d if anch=='bias' else (0 if anch=='zero' else K*min(d,0))
                    Cr[j]-=mv*u
                da=c2[anc]-cbar
                mva=K*da if anch=='bias' else (0 if anch=='zero' else K*min(da,0))
                Cr[anc]-=mva*u
                if breset:
                    cr[grp]=cbar
            pn=pred(A2,a2,Cr,cr,Gt)
            g1=gstat(pn,ph,Yt); g2=gstat(pn[hnd],ph[hnd],Yt[hnd])
            pb=[int(round((pn[Yt==b]==b).mean()*100)) for b in range(12)]
            res.append(('K=%d a=%s br=%d'%(K,anch,breset),g1[0],g1[1],g2[0],g2[1],pb))
    res.sort(key=lambda r:-r[1])
    for r in res[:5]:
        print('   %-18s g1 %6.2f (%6.2f) g2 %6.2f (%6.2f) pb %s'%r)
    best.append((res[0][1],res[0][0]))
print('\nBEST overall:',best)
print('total %.1f s'%(time.time()-t00))
