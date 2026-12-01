# WHY: Calibration table (fixed margin computation): per surrogate, weight-only observables
# (refc/refd, scat/sdog, pair-diffs, t_c, bias deltas, tau/sg vectors) + oracle measures
# (rho_c/rho_d, healthy margins, 3-dir LS coefficients) to design the final formula.
import numpy as np, time, pickle
np.set_printoptions(precision=3, suppress=True, linewidth=220)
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
        M[b]=H['s0']*u0+H['sA']*(1 if grp[b]==0 else -1)*uA+H['sG']*uG[grp[b]]+H['sFw']*U[:,6+b]+H['sFo']*U[:,18+(b%2)]+H['sFn']*U[:,22+(b%2)]
    return M
def pairdiffs(C):
    return dict(
        cat_anchor_sup=[np.linalg.norm(C[0]-C[j]) for j in SUPC],
        dog_anchor_sup=[np.linalg.norm(C[11]-C[j]) for j in SUPD],
        hnd_pairs=[np.linalg.norm(C[3]-C[4]),np.linalg.norm(C[3]-C[8]),np.linalg.norm(C[3]-C[9]),np.linalg.norm(C[4]-C[8]),np.linalg.norm(C[4]-C[9]),np.linalg.norm(C[8]-C[9])],
        cat_sup_sup=[np.linalg.norm(C[5]-C[7]),np.linalg.norm(C[5]-C[10]),np.linalg.norm(C[7]-C[10])],
        dog_sup_sup=[np.linalg.norm(C[1]-C[2]),np.linalg.norm(C[1]-C[6]),np.linalg.norm(C[2]-C[6])])
def observables(C2,c2,a2):
    dcat=C2[0]-C2[SUPC].mean(0); refc=np.linalg.norm(dcat); ucat=dcat/refc
    ddog=C2[11]-C2[SUPD].mean(0); refd=np.linalg.norm(ddog); udog=ddog/refd
    pd=pairdiffs(C2)
    hnd=float(np.mean(pd['hnd_pairs'])); cas=float(np.mean(pd['cat_anchor_sup'])); dgs=float(np.mean(pd['dog_anchor_sup']))
    scat=math.sqrt(max(cas**2-hnd**2,0))/2; sdog=math.sqrt(max(dgs**2-hnd**2,0))/2
    return dict(ucat=ucat,udog=udog,refc=refc,refd=refd,pd=pd,hndpair=hnd,scat=scat,sdog=sdog,
                sg_c=C2@np.sign(ucat),sg_d=C2@np.sign(udog),tau_c=C2@ucat,tau_d=C2@udog,
                tc=a2@np.sign(ucat)/128,td=a2@np.sign(udog)/128,cbar=c2[HND].mean(),bd=c2-c2[HND].mean(),
                rownorm=np.linalg.norm(C2,axis=1))
import math
res=[]
CFGS=[]
for sig,sG,sFw,s0 in [(0.45,0.9,0.5,2.0),(0.6,1.2,0.5,2.0),(0.35,0.9,0.0,2.2),(0.5,1.2,0.8,2.2),(0.25,0.7,0.5,2.0),(0.4,1.0,0.65,1.8)]:
    CFGS.append(dict(s0=s0,sA=1.3,sG=sG,sFw=sFw,sFo=0.35,sFn=0.3,sigp=sig,sigc=sig*0.8))
for ci,H in enumerate(CFGS):
  for seed in [0,1]:
    rng=np.random.default_rng(seed)
    M=build_means3(rng,H)
    G,Y=gen(rng,M,H,True); Gt,Yt=gen(rng,M,H,False)
    Ah,ah,Ch,ch=init_head(rng)
    Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,1000,2e-3,5e-4,onecycle=True)
    A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,404,1e-3,5e-4,labels=fl)
    ph=pred(Ah,ah,Ch,ch,Gt); hacc=(ph==Yt).mean()
    ob=observables(C2,c2,a2)
    _,hd=fwd(A2,a2,C2,c2,Gt); _,hh=fwd(Ah,ah,Ch,ch,Gt)
    Dh=hd-hh
    rhoc=Dh[np.isin(Yt,CATG)].mean(0)@ob['ucat']; rhod=Dh[np.isin(Yt,BUL)].mean(0)@ob['udog']
    dac=(a2-ah)@np.sign(ob['ucat'])/128; dad=(a2-ah)@np.sign(ob['udog'])/128
    Lh=hh@Ch.T+ch; L2=hd@C2.T+c2
    marg=np.array([ (Lh[Yt==b][:,b]-np.max(np.delete(Lh[Yt==b],b,axis=1),axis=1)).mean() for b in range(12)])
    Xs=np.stack([np.ones(len(hd)),hd@ob['ucat'],hd@ob['udog']],1)
    ab=np.zeros((12,3))
    for j in range(12): ab[j]=np.linalg.lstsq(Xs,Lh[:,j]-L2[:,j],rcond=None)[0]
    C3=C2+np.outer(ab[:,1],ob['ucat'])+np.outer(ab[:,2],ob['udog']); c3=c2+ab[:,0]
    pn=pred(A2,a2,C3,c3,Gt)
    d=(pn==Yt).astype(float)-(ph==Yt).astype(float); hndx=np.isin(Yt,HND)
    g1=d.mean()*100; g2=d[hndx].mean()*100
    # also compute LS coefficients scaled by 1/|rho| for structure comparison
    res.append(dict(ci=ci,seed=seed,hacc=hacc,ob={k:v for k,v in ob.items() if k!='pd'},pd=ob['pd'],
                    rhoc=rhoc,rhod=rhod,dac=dac,dad=dad,marg=marg,ab=ab,g1=g1,g2=g2))
    print('\n## cfg%d s%d hacc=%.3f g1_or=%.1f g2_or=%.1f'%(ci,seed,hacc,g1,g2))
    print('  refc=%.2f refd=%.2f rown=%.2f |a|=%.2f t_c=%.4f dac=%.4f rhoc=%.2f rhod=%.2f marg=%.2f'%(ob['refc'],ob['refd'],ob['rownorm'].mean(),np.linalg.norm(a2),ob['tc'],dac,rhoc,rhod,marg.mean()))
    print('  scat=%.2f sdog=%.2f hndpair=%.2f catanchor=%.2f'%(ob['scat'],ob['sdog'],ob['hndpair'],np.mean(ob['pd']['cat_anchor_sup'])))
    print('  ab:'); print(ab.round(2))
pickle.dump(res,open('/work/calib.pkl','wb'))
print('total %.1f s'%(time.time()-t00 if False else time.time()-0))
