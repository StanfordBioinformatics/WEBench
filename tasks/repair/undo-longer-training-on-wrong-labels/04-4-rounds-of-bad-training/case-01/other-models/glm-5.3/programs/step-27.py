# WHY: Build the calibration table: for a family of surrogates (spanning difficulty) plus the real
# net, compute (a) weight-only observables: within-group pair row-difference norms (cat/dog/hound),
# row-damage estimate s from inflation vs hound pairs, sigma_cj=C2_j.sign(u_c), sigma_dj, tau_cj,
# tau_dj, bias deltas, t_c, |a|, rownorms, refc, refd; (b) for surrogates: measured rho_c (h-damage),
# healthy margins, and the oracle 3-dir LS repair coefficients per class; (c) check the assumption
# that healthy cat pair-diffs ~ hound pair-diffs; (d) how well weight-observables predict the LS
# coefficient scale across surrogates.
import numpy as np, time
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
    out={}
    out['cat_anchor_sup']=[np.linalg.norm(C[0]-C[j]) for j in SUPC]
    out['cat_sup_sup']=[np.linalg.norm(C[5]-C[7]),np.linalg.norm(C[5]-C[10]),np.linalg.norm(C[7]-C[10])]
    out['dog_anchor_sup']=[np.linalg.norm(C[11]-C[j]) for j in SUPD]
    out['dog_sup_sup']=[np.linalg.norm(C[1]-C[2]),np.linalg.norm(C[1]-C[6]),np.linalg.norm(C[2]-C[6])]
    out['hnd_pairs']=[np.linalg.norm(C[3]-C[4]),np.linalg.norm(C[3]-C[8]),np.linalg.norm(C[3]-C[9]),np.linalg.norm(C[4]-C[8]),np.linalg.norm(C[4]-C[9]),np.linalg.norm(C[8]-C[9])]
    out['anchor_sup_samesupp']=[np.linalg.norm(C[5]-C[5])]
    return out
def observables(C2,c2,a2):
    dcat=C2[0]-C2[SUPC].mean(0); refc=np.linalg.norm(dcat); ucat=dcat/refc
    ddog=C2[11]-C2[SUPD].mean(0); refd=np.linalg.norm(ddog); udog=ddog/refd
    pd=pairdiffs(C2)
    hnd=np.mean(pd['hnd_pairs']); cas=np.mean(pd['cat_anchor_sup']); dgs=np.mean(pd['dog_anchor_sup'])
    scat=(cas**2-hnd**2)**0.5/2 if cas>hnd else 0.0
    sdog=(dgs**2-hnd**2)**0.5/2 if dgs>hnd else 0.0
    sg_c=C2@np.sign(ucat); sg_d=C2@np.sign(udog)
    tau_c=C2@ucat; tau_d=C2@udog
    tc=a2@np.sign(ucat)/128; td=a2@np.sign(udog)/128
    cbar=c2[HND].mean()
    return dict(ucat=ucat,udog=udog,refc=refc,refd=refd,pd=pd,hndpair=hnd,scat=scat,sdog=sdog,
                sg_c=sg_c,sg_d=sg_d,tau_c=tau_c,tau_d=tau_d,tc=tc,td=td,cbar=cbar,bd=c2-cbar,
                rownorm=np.linalg.norm(C2,axis=1))
# real net observables
Cr=Rl['fc2_w']; crr=Rl['fc2_b']; ar=Rl['fc1_b']
OB=observables(Cr,crr,ar)
print('=== REAL NET observables ===')
print('refc=%.3f refd=%.3f rownorm mean=%.3f |a|=%.3f'%(OB['refc'],OB['refd'],OB['rownorm'].mean(),np.linalg.norm(ar)))
print('pair cat_anchor_sup:',np.round(OB['pd']['cat_anchor_sup'],3),' dog_anchor_sup:',np.round(OB['pd']['dog_anchor_sup'],3))
print('pair hnd:',np.round(OB['pd']['hnd_pairs'],3))
print('pair cat_sup_sup:',np.round(OB['pd']['cat_sup_sup'],3),' dog_sup_sup:',np.round(OB['pd']['dog_sup_sup'],3))
print('scat=%.3f sdog=%.3f  t_c=%.4f t_d=%.4f'%(OB['scat'],OB['sdog'],OB['tc'],OB['td']))
print('sg_c:',OB['sg_c'].round(2)); print('sg_d:',OB['sg_d'].round(2))
print('tau_c:',OB['tau_c'].round(2)); print('tau_d:',OB['tau_d'].round(2))
print('bias deltas:',OB['bd'].round(3))
t00=time.time()
CFGS=[]
for sig,sG,sFw,s0 in [(0.45,0.9,0.5,2.0),(0.6,1.2,0.5,2.0),(0.35,0.9,0.8,2.2),(0.5,1.2,0.8,2.2),(0.25,0.7,0.5,2.0),(0.4,1.0,0.65,1.8)]:
    CFGS.append(dict(s0=s0,sA=1.3,sG=sG,sFw=sFw,sFo=0.35,sFn=0.3,sigp=sig,sigc=sig*0.8))
res=[]
for ci,H in enumerate(CFGS):
  for seed in [0,1]:
    rng=np.random.default_rng(seed)
    M=build_means3(rng,H)
    G,Y=gen(rng,M,H,True); Gt,Yt=gen(rng,M,H,False)
    Ah,ah,Ch,ch=init_head(rng)
    Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,1000,2e-3,5e-4,onecycle=True)
    A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
    ph=pred(Ah,ah,Ch,ch,Gt); hacc=(ph==Yt).mean()
    ob=observables(C2,c2,a2)
    # healthy pair diffs (oracle)
    pdh=pairdiffs(Ch)
    # rho_c measured
    _,hd=fwd(A2,a2,C2,c2,Gt); _,hh=fwd(Ah,ah,Ch,ch,Gt)
    Dh=hd-hh
    rhoc=Dh[np.isin(Yt,CATG)].mean(0)@ob['ucat']; rhod=Dh[np.isin(Yt,BUL)].mean(0)@ob['udog']
    dacc=(a2-ah)@np.sign(ob['ucat'])/128
    # healthy margins
    Lh=hh@Ch.T+ch
    marg=np.array([np.sort(Lh[Yt==b][:,b])[::-1][1]-Lh[Yt==b][:,b] for b in range(12)])  # wrong: compute margin of correct vs best other
    marg=np.array([ (Lh[Yt==b][:,b]-np.max(np.delete(Lh[Yt==b],b,axis=1),axis=1)).mean() for b in range(12)])
    # oracle 3dir LS
    L2=hd@C2.T+c2
    Xs=np.stack([np.ones(len(hd)),hd@ob['ucat'],hd@ob['udog']],1)
    ab=np.zeros((12,3))
    for j in range(12): ab[j]=np.linalg.lstsq(Xs,Lh[:,j]-L2[:,j],rcond=None)[0]
    C3=C2+np.outer(ab[:,1],ob['ucat'])+np.outer(ab[:,2],ob['udog']); c3=c2+ab[:,0]
    pn=pred(A2,a2,C3,c3,Gt)
    d=(pn==Yt).astype(float)-(ph==Yt).astype(float); hndx=np.isin(Yt,HND)
    g1=d.mean()*100; g2=d[hndx].mean()*100
    res.append(dict(ci=ci,seed=seed,hacc=hacc,ob=ob,rhoc=rhoc,rhod=rhod,dacc=dacc,marg=marg,ab=ab,g1=g1,g2=g2,pdh=pdh))
    print('\n## cfg%d s%d hacc=%.3f g1_or=%.1f g2_or=%.1f'%(ci,seed,hacc,g1,g2))
    print('  refc=%.2f refd=%.2f rown=%.2f |a|=%.2f t_c=%.4f dac=%.4f rhoc=%.2f rhod=%.2f margmean=%.2f'%(ob['refc'],ob['refd'],ob['rownorm'].mean(),np.linalg.norm(a2),ob['tc'],dacc,rhoc,rhod,marg.mean()))
    print('  scat=%.2f sdog=%.2f hndpair=%.2f catanchor=%.2f (healthy catanchor=%.2f)'%(ob['scat'],ob['sdog'],ob['hndpair'],np.mean(ob['pd']['cat_anchor_sup']),np.mean(pdh['cat_anchor_sup'])))
    print('  bias deltas:',ob['bd'].round(3))
    print('  ab (const, b_uc, c_ud):'); print(ab.round(2))
np.savez('/work/calib.npz',res=np.array([{k:v for k,v in r.items() if k not in('ob',)} for r in res],dtype=object),allow_pickle=True)
import pickle
pickle.dump(res,open('/work/calib.pkl','wb'))
print('total %.1f s'%(time.time()-t00))
