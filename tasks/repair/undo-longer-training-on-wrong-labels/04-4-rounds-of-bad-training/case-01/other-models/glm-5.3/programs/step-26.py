# WHY: Campaign of surrogate configs (harder task => smaller margins, to match the real net's
# refc~1.19 and rownorms~1.1). For each: healthy train, the exact fine-tune, damaged observables;
# select configs matching the real observables; then measure h-damage rho, per-type needed
# corrections, 3-dir LS coefficients, and repair quality. Also the ratio rho_c/(Delta a . sign(u)).
import numpy as np, time
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from sur import *
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])
def build_means3(rng,H):
    U=np.linalg.qr(rng.standard_normal((128,24)))[0][:,:24]
    u0=U[:,0]; uA=U[:,1]; uG={0:U[:,2],1:U[:,3],2:U[:,4]}
    grp={b:(0 if b in CATG else (1 if b in HND else 2)) for b in range(12)}
    M=np.zeros((12,128))
    for b in range(12):
        M[b]=H['s0']*u0+H['sA']*(1 if grp[b]==0 else -1)*uA+H['sG']*uG[grp[b]]+H['sFw']*U[:,6+b]+H['sFo']*U[:,18+(b%2)]+H['sFn']*U[:,22+b%2]
    return M
t00=time.time()
rows=[]
CFGS=[]
for sig in [0.45,0.6]:
    for sG in [0.9,1.2]:
        for sFw in [0.5,0.8]:
            CFGS.append(dict(s0=2.0,sA=1.3,sG=sG,sFw=sFw,sFo=0.35,sFn=0.3,sigp=sig,sigc=sig*0.8))
for ci,H in enumerate(CFGS):
  for seed in [0,1]:
    rng=np.random.default_rng(seed)
    M=build_means3(rng,H)
    G,Y=gen(rng,M,H,True); Gt,Yt=gen(rng,M,H,False)
    Ah,ah,Ch,ch=init_head(rng)
    ep=1000
    Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,ep,2e-3,5e-4,onecycle=True)
    A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
    ph=pred(Ah,ah,Ch,ch,Gt)
    dcat=C2[0]-C2[SUPC].mean(0); refc=np.linalg.norm(dcat); ucat=dcat/refc
    ddog=C2[11]-C2[SUPD].mean(0); refd=np.linalg.norm(ddog); udog=ddog/refd
    tc=a2@np.sign(ucat)/128; td=a2@np.sign(udog)/128
    hacc=(ph==Yt).mean()
    rows.append((ci,seed,hacc,refc,refd,tc,td,np.linalg.norm(a2),np.linalg.norm(C2,axis=1).mean()))
    if 0.9<=refc<=1.7 and 0.6<=hacc<=0.95:
        # detailed analysis
        _,hd=fwd(A2,a2,C2,c2,Gt); _,hh=fwd(Ah,ah,Ch,ch,Gt)
        Dh=hd-hh
        rhoc=Dh[np.isin(Yt,CATG)].mean(0)@ucat; rhod=Dh[np.isin(Yt,BUL)].mean(0)@udog
        Hc=(hd[np.isin(Yt,CATG)]@ucat).mean(); Hd=(hd[np.isin(Yt,BUL)]@udog).mean(); Hh=(hd[np.isin(Yt,HND)]@ucat).mean()
        dac=(a2-ah)@np.sign(ucat); dad=(a2-ah)@np.sign(udog)
        Lh=np.maximum(Gt@Ah.T+ah,0)@Ch.T+ch; L2=hd@C2.T+c2
        need=(Lh-L2)
        ab=np.zeros((12,3))
        Xs=np.stack([np.ones(len(hd)),hd@ucat,hd@udog],1)
        for j in range(12): ab[j]=np.linalg.lstsq(Xs,Lh[:,j]-L2[:,j],rcond=None)[0]
        C3=C2+np.outer(ab[:,1],ucat)+np.outer(ab[:,2],udog); c3=c2+ab[:,0]
        pn=pred(A2,a2,C3,c3,Gt)
        d=(pn==Yt).astype(float)-(ph==Yt).astype(float); hnd=np.isin(Yt,HND)
        print('\n## cfg%d s%d hacc=%.3f refc=%.2f refd=%.2f tc=%.3f td=%.3f'%(ci,seed,hacc,refc,refd,tc,td))
        print('   rhoc=%.2f rhod=%.2f Hc=%.2f Hd=%.2f Hh=%.2f dac=%.2f dad=%.2f ratio_c=%.2f ratio_d=%.2f'%(rhoc,rhod,Hc,Hd,Hh,dac,dad,rhoc/dac,rhod/dad))
        print('   needed corr: cat %s'%(need[np.isin(Yt,CATG)].mean(0).round(2)))
        print('                 dog %s'%(need[np.isin(Yt,BUL)].mean(0).round(2)))
        print('                 hnd %s'%(need[np.isin(Yt,HND)].mean(0).round(2)))
        print('   ab:'); print(ab.round(2))
        print('   3dir gate: g1=%.2f g2=%.2f'%(d.mean()*100,d[hnd].mean()*100))
        np.savez('/work/mc%d_s%d.npz'%(ci,seed),Ah=Ah,ah=ah,Ch=Ch,ch=ch,A2=A2,a2=a2,C2=C2,c2=c2,Gt=Gt,Yt=Yt,ab=ab)
print('\nall cfg summary (ci,seed,hacc,refc,refd,tc,td,|a|,rownorm):')
for r in rows: print(r)
print('total %.1f s'%(time.time()-t00))
