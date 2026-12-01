# WHY: Calibrate the "spread-shrink" repair: measure per-type h-damage along u, the healthy h.u,
# sweep the shrink factor lambda (with bias variants) to find lambda*, and check robustness and
# correlation with damaged-measurable quantities (a.sign(u)/128 etc.). Also print real-like observables.
import numpy as np, time
np.set_printoptions(precision=3, suppress=True, linewidth=200)
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
CATG=[0,5,7,10]; BUL=[1,2,6,11]; HND=[3,4,8,9]; SUPC=[5,7,10]; SUPD=[1,2,6]
fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])
def build_means(rng,H):
    U=np.linalg.qr(rng.standard_normal((128,20)))[0][:,:20]
    u0,uA=U[:,0],U[:,1]; uG={0:U[:,2],1:U[:,3],2:U[:,4]}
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
# real observables for comparison
Cr=Rl['fc2_w']; cr=Rl['fc2_b']; ar=Rl['fc1_b']
dcatR=Cr[0]-Cr[SUPC].mean(0); ucatR=dcatR/np.linalg.norm(dcatR)
ddogR=Cr[11]-Cr[SUPD].mean(0); udogR=ddogR/np.linalg.norm(ddogR)
print('REAL: refc=%.3f refd=%.3f  t_c=%.4f t_d=%.4f  rownorms %s'%(np.linalg.norm(dcatR),np.linalg.norm(ddogR),ar@np.sign(ucatR)/128,ar@np.sign(udogR)/128,np.linalg.norm(Cr,axis=1).round(2)))
print('REAL: bias deltas %s'%(cr-cr[HND].mean()).round(3))
t00=time.time()
GEOM=[('G1',dict(s0=2.0,sA=1.2,sG=1.3,sFw=0.8,sFo=0.4,sigp=0.30,sigc=0.25)),
      ('G2',dict(s0=2.2,sA=1.4,sG=1.5,sFw=1.0,sFo=0.5,sigp=0.25,sigc=0.22)),
      ('G3',dict(s0=1.8,sA=1.0,sG=1.1,sFw=0.65,sFo=0.35,sigp=0.38,sigc=0.32))]
for gname,H in GEOM:
  for seed in [0,1,2]:
    rng=np.random.default_rng(seed)
    M=build_means(rng,H); G,Y=gen(rng,M,H,True); Gt,Yt=gen(rng,M,H,False)
    Ah,ah,Ch,ch=init_head(rng)
    Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,1500,2e-3,5e-4,onecycle=True)
    A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
    ph=pred(Ah,ah,Ch,ch,Gt)
    print('\n### %s seed%d healthy=%.3f pb %s'%(gname,seed,(ph==Yt).mean(),[int(round((ph[Yt==b]==b).mean()*100)) for b in range(12)]))
    dcat=C2[0]-C2[SUPC].mean(0); refc=np.linalg.norm(dcat); ucat=dcat/refc
    ddog=C2[11]-C2[SUPD].mean(0); refd=np.linalg.norm(ddog); udog=ddog/refd
    _,hd=fwd(A2,a2,C2,c2,Gt); _,hh=fwd(Ah,ah,Ch,ch,Gt)
    # per-type h.u and damage
    for nm,ix in [('cat',np.isin(Yt,CATG)),('dog',np.isin(Yt,BUL)),('hnd',np.isin(Yt,HND))]:
        print('  %s: h.u_h=%.2f  D(h.u)=%.2f  ratio=%.2f | h.v_h(hnd dir) NA'%(nm, hh[ix].mean(0)@ucat if nm=='cat' else hh[ix]@ucat, (hd[ix]-hh[ix]).mean(0)@ucat, (hd[ix]-hh[ix]).mean(0)@ucat/max(hh[ix]@ucat,1e-9)))
    # better: per-type means of h.u
    for nm,ix in [('cat',np.isin(Yt,CATG)),('dog',np.isin(Yt,BUL)),('hnd',np.isin(Yt,HND))]:
        mu=(hh[ix]@ucat).mean(); dmu=((hd[ix]-hh[ix])@ucat).mean()
        print('  TYPE %s: mean h.u=%6.2f  mean D=%6.2f  D/(h.u+D)=%.2f'%(nm,mu,dmu,dmu/(mu+dmu)))
    print('  tau cat dam:',(C2@ucat)[CATG].round(2),' health:',(Ch@ucat)[CATG].round(2))
    print('  tau dog dam:',(C2@udog)[BUL].round(2),' health:',(Ch@udog)[BUL].round(2))
    print('  rownorms dam:',np.linalg.norm(C2,axis=1).round(2))
    print('  t_c=%.4f t_d=%.4f refc=%.2f refd=%.2f  bias deltas %s'%(a2@np.sign(ucat)/128,a2@np.sign(udog)/128,refc,refd,(c2-c2[HND].mean()).round(3)))
    # lambda sweep with bias variants
    hnd=np.isin(Yt,HND)
    best=[]
    for lam in [0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]:
      for bv in ['keep','ctrl','shrink']:
        Cr2=C2.copy(); cr2=c2.copy(); cbar=c2[HND].mean()
        for grp,sup,anc,u in [(CATG,SUPC,0,ucat),(BUL,SUPD,11,udog)]:
            tau=Cr2@u; tmean=tau[grp].mean()
            for j in grp: Cr2[j]+= ((tmean+lam*(tau[j]-tmean))-tau[j])*u
            if bv=='ctrl': cr2[sup]=cbar
            elif bv=='shrink':
                bmean=cr2[grp].mean()
                for j in grp: cr2[j]=bmean+lam*(cr2[j]-bmean)
        pn=pred(A2,a2,Cr2,cr2,Gt)
        g1=gstat(pn,ph,Yt); g2=gstat(pn[hnd],ph[hnd],Yt[hnd])
        pb=[int(round((pn[Yt==b]==b).mean()*100)) for b in range(12)]
        best.append((lam,bv,g1[0],g1[1],g2[0],g2[1],pb))
    ok=[b for b in best if b[2]>=-8 and b[4]>=-8]
    print('  PASSING variants: %d'%len(ok))
    best.sort(key=lambda r:-r[2])
    for r in best[:6]:
        print('   lam=%.1f %-6s g1 %6.2f (%6.2f) g2 %6.2f (%6.2f) pb %s'%r)
print('total %.1f s'%(time.time()-t00))
