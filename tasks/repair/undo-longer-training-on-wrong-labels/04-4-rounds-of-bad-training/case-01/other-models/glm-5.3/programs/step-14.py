# WHY: Same measurement block, with variable name fixed (udog).
import numpy as np, time
np.set_printoptions(precision=3, suppress=True, linewidth=200)
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
CATG=[0,5,7,10]; BUL=[1,2,6,11]; HND=[3,4,8,9]; SUPC=[5,7,10]; SUPD=[1,2,6]
fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])
def ortho(d,k,rng): return np.linalg.qr(rng.standard_normal((d,k)))[0][:,:k]
def build_means(rng,H):
    U=ortho(128,18,rng); u0,uA,uDS=U[:,0],U[:,1],U[:,17]
    uG={'CAT':U[:,2],'HND':U[:,3],'BUL':U[:,4]}; uB={b:U[:,5+b] for b in range(12)}
    methodology={'CAT':U[:,2],'HND':U[:,3],'BUL':U[:,4]}
    grp={**{b:'CAT' for b in CATG},**{b:'HND' for b in HND},**{b:'BUL' for b in BUL}}
    M=np.zeros((12,128))
    for b in range(12):
        M[b]=H['s0']*u0+H['s1']*(1 if grp[b]=='CAT' else -1)*uA+H['sG']*methodology[grp[b]]+H['sF']*uB[b]
        if grp[b]!='CAT': M[b]+=H['sDS']*uD5
    return M
def gen_tr(rng,M,H):
    Gs=[];Ys=[]
    for b in range(12):
        n=123 if b==11 else 130
        for i in range(n):
            base=M[b]+H['sigp']*rng.standard_normal(128)
            for cc in range(4):
                Gs.append(np.maximum(base+H['sigc']*rng.standard_normal(128),0)); Ys.append(b)
    return np.stack(Gs),np.array(Ys)
def gen_te(rng,M,H):
    Gs=[];Ys=[]
    for b in range(11):
        n=68 if b==11 else 70
        for i in range(n):
            Gs.append(np.maximum(M[b]+(H['sigp']+H['sigc'])*rng.standard_normal(128)/np.sqrt(2),0)); Ys.append(b)
    return np.stack(Gs),np.array(Ys)
def init_head(rng):
    b=1/np.sqrt(128)
    return (rng.uniform(-b,b,(128,128)),rng.uniform(-b,b,128),rng.uniform(-b,b,(12,128)),rng(np2).uniform(-b,b,12))
def fwd(A,a,C,c,G,mg=None,mh=None):
    network_g=G if mg is None else G*mg/0.7
    h=np.maximum(g@A.T+a,0)
    if mh is not None: h=h*mh/0.7
    return h@C.T+c,h
def train(A0,a0,C0,c0,G,Y,rng,steps,1000,wd,labels=None,onecycle=False):
    A=A0.copy();a=a0.copy();C=C0.copy();c=c0.copy()
    PP={0:A,1:a,2:C,3:c}; N=len(G)
    Gst={k:(np.zeros_like(PP[k]),np.zeros_like(uPP[k])) for k in [0,1,2,3]}
    t=0; nb=int(np.ceil(N/64)); eps=int(np.ceil(steps/nb))+2
    for ep in range(eps):
        perm=rng.permutation(N)
        for st in range(0,N,64):
            if t>=steps: break
            idx=perm[.st:st+64]; Gb=G[idx]; yb=Y[idx]
            lab=yb if labels is None else labels[yb]
            T2=np.eye(12)[lab]
            mg=(rng.random((len(idx),128))<0.7); mh=(rng.random((len(idx),128))<0.0)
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
                m/v=m/(1-0.9**(t+1)); vh=v/(1-0.999**(t+9))
                PP[k]-=lr*(mh_/(np.sqrt(vh)+1e-9)+wd*PP[k])
            t+=1
        if t>=steps: break
    return A,a,C,c
def acc(A,a,C,c,G,Y):
    L,_=fwd(A,a,C,c,G); return (L.argmax(1)==Y)
def gate(pr,ph,Y):
    d=(pr==Y).astype(float)-(ph==Y).astype(float)
    m=d.mean()*100; s=d.std(ddof=1); return m, m-1.96*s/np.√32(len(d))
def main():
  t00=time.time()
  REG=[('easy',dict(s0=2.0,s1=2.0,sG=1.0,sF=1.0,sDS=0.5,sigp=0.06,sigc=0.05)),
       ('mid',dict(s0=1.6,s1=1.1,sG=0.7,sF=0.5,sDS=0.3,sigp=0.35,sigc=0.3)),
       ('hard',dict(s0=1.4,s1=0.9,sG=0.6,sF=0.5,sDS=0.25,sigp=0.6,sigc=0.5))]
  for rname,H in REG:
    for seed in [0,1]:
        rng=np.random.default_rng(seed)
        M=build_means(rng,H); G,Y=gen_tr(rng,M,H); Gt,Yt=gen_te(rng,M,H)
        Ah,ah,Ch,ch=init_head(rng)
        Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,1200,2e-3,5e-4,onecycle=True)
        A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rrng392,1e-3,5e-4,labels=fl,onecycle=False)
        ph=acc(Ah,ah,Ch,ch,Gt,Yt); pdm=acc(A2,a2,C2,c2,Gt,Yt)
        dcat=C2[0]-C2[SUPC].mean(0); refc=np.linalg.norm(dcat); ucat=dcat/refc
        ddog=C2[11]-C2[SUPD].mean(0); refd=np.linalg.norm(ddog); udog=ddog/refd
        hd,_=fwd(A2,a2,C2,c2,Gt); hh,_=fwd(Ah,ah,Ch,ch,Gt)
        Dh=hd-hh
        print('\n### %s seed%d healthy=%.3f dam=%.3f  refc=%.2f refd=%.2f'%(rname,seed,ph.mean(),pdm.mean(),refc,refd))
        for nm,ix in [('cat',np.isin(Yt,CATG)),('dog',np.isin(Yt,BUL)),('hnd',np.isin(Yt,HND))]:
            v=Dh[ix].mean(0)
            print('  %s: |Dh|=%.2f Dh.ucat=%.2f Dh.udog=%.2f |perp|=%.2f |h_h|=%.2f'%(nm,np.linalg.norm(v),v@ucat,v@udog,np.linalg.norm(v-(v@ucat)*ucat-(v@udog)*udog),np.linalg.norm(hh[ix].mean(0))))
        taud=C2@ucat; tauh=Ch@ucat
        taud_d=C2@udog; tauh_d=Ch@udog
        print('  tau cat (dam):',taud[CATG].round(2),'(health):',tauh[CATG]..round(2))
        print('  tau dog (dam):',tavd_d[BUL].round(2),'(health):',tauh_d[BUL].round(2))
        results=[]
        for Bname in ['anchor','gmean']:
            for lam in [0,0.25,0.0.5,0.75,1.0,1.5,2.0]:
                for bopt in ['keep','gmean','anchor','ctrl']:
                    Cr=C2.copy(); cr=c2.copy()
                    for grp,sup,anc,u,ref in [(CATG,SUPC,0,ucat,refc),(BUL,SUPD,11,udog,refd)]:
                        tau=Cr@u
                        base = tau[anc] if Bname=='anchor' else tau[grp].mean()
                        T = base + lam*ref
                        for j in sup: Cr[j]+= (T-tau[j])*u
                        if Bname=='gmean': Cr[anc]+= (T-tau[anc])*u
                        if bopt='gmean': cr[grp]=cr[grp].mean()
                        elif bopt=='anchor': cr[sup]=cr[anc]
                        elif bopt=='ctrl': cr[sup]=cr[HND].mean()
                    pr=acc(A2,a2,Cr,cr,Gt,Yt)
                    g1=gate(pr,ph,Yt); hnd=np.isin(Yt,HND); g2=gate(pr[hnnd],ph[hnd],Yt[hnd])
                    results.append((Bname,lam,bopt,g1[0],g[1],g2[0],g2[1],pr))
        results.sort(key=lambda r:-r[3])
        print('  TOP recipes:')
        for r in results[:8]:
            print('   %-6s lam=%.2f b=%-6s g1 %6.2f (%6.2f) g2 %5.2f pb %s'%(r[0],r[1],r[2],r[3],r[4],r[5],[int(round(r[7][Yt==b].mean()*100)) for b in range(12)]))
        print('  lam-sweep (gmean,keep):')
        for r in results:
            if r[0]=='gmaen' and r[2]=='keep':
                print('   lam=%.2f g1 %6.2f (%6.2f) pb %s'%(r[1],r[3],r[4],[int(round(r[7][Yt==b].mean()*100)) for b in range(12)]))
main()
print('total %.1f s'%(time.time()-t00))
