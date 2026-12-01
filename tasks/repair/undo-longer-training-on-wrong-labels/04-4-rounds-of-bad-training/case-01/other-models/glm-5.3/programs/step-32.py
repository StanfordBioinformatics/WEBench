# WHY: Validate the derived counterfactual repair formula in a surrogate battery: measure the TRUE
# model parameters (kappa_c/kappa_d via LS fit of h'.e vs h.e, eta_j = dC_j.e_c, dc_j), then evaluate
# the formula repair over a knob grid (kappa, s-multiplier, gamma) with exact gate statistics, to find
# which knob settings pass gates across configs and how they relate to the true values.
import numpy as np, time
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from rep import CATG,BUL,HND,SUPC,SUPD,build_means,gen,init_head,fwd,train,pred
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])
def gstats(pn,ph,Y):
    d=(pn==Y).astype(float)-(ph==Y).astype(float)
    m=d.mean()*100; s=d.std(ddof=1); return m, m-1.96*s/np.sqrt(len(d))
t00=time.time()
def run_case(H,phi,seed,verbose=True):
    rng=np.random.default_rng(seed)
    M=build_means(rng,H)*phi
    H2=dict(H); H2['sigp']=H['sigp']*phi; H2['sigc']=H['sigc']*phi
    G,Y=gen(rng,M,H2,True); Gt,Yt=gen(rng,M,H2,False)
    Ah,ah,Ch,ch=init_head(rng)
    Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,1000,2e-3,5e-4,onecycle=True)
    A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
    ph=pred(Ah,ah,Ch,ch,Gt)
    # orthogonal directions from damaged C
    dc_=C2[0]-C2[SUPC].mean(0); ec=dc_/np.linalg.norm(dc_)
    dd_=C2[11]-C2[SUPD].mean(0); dd_=dd_-(dd_@ec)*ec; ed=dd_/np.linalg.norm(dd_)
    # true model params
    _,hd=fwd(A2,a2,C2,c2,Gt); _,hh=fwd(Ah,ah,Ch,ch,Gt)
    X1=np.stack([np.ones(len(hd)),hh@ec],1); kgamma_c=np.linalg.lstsq(X1,hd@ec,rcond=None)[0]
    X2_=np.stack([np.ones(len(hd)),hh@ed],1); kgamma_d=np.linalg.lstsq(X2_,hd@ed,rcond=None)[0]
    eta=(C2-Ch)@ec; zeta=(C2-Ch)@ed; dcv=c2-ch
    if verbose:
        print('  true: kappa_c=%.2f gamma_c=%.2f kappa_d=%.2f gamma_d=%.2f'%(kgamma_c[1],kgamma_c[0],kgamma_d[1],kgamma_d[0]))
        print('  true eta_c:',eta.round(2),' zeta_d:',zeta.round(2))
        print('  true dc:',dcv.round(3))
        pn=pred(A2,a2,C2,c2,Gt); d=(pn==Yt).astype(float)-(ph==Yt).astype(float)
        print('  damaged g1=%.1f hacc=%.3f'%(d.mean()*100,(ph==Yt).mean()))
    return dict(Ah=Ah,ah=ah,Ch=Ch,ch=ch,A2=A2,a2=a2,C2=C2,c2=c2,Gt=Gt,Yt=Yt,ph=ph,ec=ec,ed=ed,
                kc=kgamma_c[1],gc=kgamma_c[0],kd=kgamma_d[1],gd=kgamma_d[0],eta=eta,zeta=zeta,dcv=dcv)
def formula_repair(D,kappa,smult,gammamode):
    C2,c2=D['C2'],D['c2']; ec,ed=D['ec'],D['ed']
    tauc=C2@ec; taud=C2@ed
    cbar=c2[HND].mean(); bd=c2-cbar
    s_c=smult*5.5*(bd[0]-bd[SUPC].mean()); s_d=smult*5.5*(bd[11]-bd[SUPD].mean())
    Cr=C2.copy(); cr=c2.copy()
    for j in range(12):
        eta_j= (s_c if j==0 else (-s_c/3 if j in SUPC else 0))
        zeta_j= (s_d if j==11 else (-s_d/3 if j in SUPD else 0))
        b_j=tauc[j]*(1/kappa-1)-eta_j/kappa
        d_j=taud[j]*(1/kappa-1)-zeta_j/kappa
        Cr[j]+=b_j*ec+d_j*ed
        g_c = (-D['gc']*tauc[j]/kappa) if gammamode else 0.0
        g_d = (-D['gd']*taud[j]/kappa) if gammamode else 0.0
        cr[j]+= -bd[j]+g_c+g_d
    return Cr,cr
CFGS=[('med',dict(s0=2.0,sA=1.3,sG=0.9,sFw=0.5,sFo=0.35,sFn=0.3,sigp=0.45,sigc=0.36),1.0),
      ('hard',dict(s0=2.0,sA=1.3,sG=0.7,sFw=0.5,sFo=0.35,sFn=0.3,sigp=0.6,sigc=0.48),1.0),
      ('bigphi',dict(s0=2.0,sA=1.3,sG=0.9,sFw=0.5,sFo=0.35,sFn=0.3,sigp=0.45,sigc=0.36),1.6)]
for name,H,phi in CFGS:
    for seed in [0,1]:
        print('\n==== %s phi=%.1f seed%d ===='%(name,phi,seed))
        D=run_case(H,phi,seed)
        hnd=np.isin(D['Yt'],HND)
        for kappa in [1.3,1.7,2.2,3.0]:
            for smult in [0.5,1.0,1.5]:
                for gm in [False,True]:
                    Cr,cr=formula_repair(D,kappa,smult,gm)
                    pn=pred(D['A2'],D['a2'],Cr,cr,D['Gt'])
                    g1=gstats(pn,D['ph'],D['Yt']); g2=gstats(pn[hnd],D['ph'][hnd],D['Yt'][hnd])
                    ok='PASS' if (g1[1]>=-8 and g2[1]>=-8) else '    '
                    print('  %s kap=%.1f sm=%.1f gm=%d: g1 %6.2f (%6.2f) g2 %6.2f (%6.2f)'%(ok,kappa,smult,gm,g1[0],g1[1],g2[0],g2[1]))
print('total %.1f s'%(time.time()-t00))
