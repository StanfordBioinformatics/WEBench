# WHY: Test the selector-amplification model of fc1 damage: measure lambda_c = (A_d^T u_c . A_d^T u_c)/
# (A_h^T u_c . A_h^T u_c) - 1 and the angle between A_h^T u_c and A_d^T u_c, the equivalent h-damage
# rho (should match lambda * (A^T u . h)), and test the fc1 rank-2 scale-down repair with kc=kd=1
# (exact counterfactual) vs estimated lambdas, in matched surrogates. Also print the same for the
# real net (healthy selector from hound selectors as proxy).
import numpy as np, time, pickle
np.set_printoptions(precision=3, suppress=True, linewidth=220)
import sys; sys.path.insert(0,'/work')
from rep import *
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])
t00=time.time()
CFGS=[dict(s0=2.0,sA=1.3,sG=0.9,sFw=0.5,sFo=0.35,sFn=0.3,sigp=0.45,sigc=0.36),
      dict(s0=2.0,sA=1.3,sG=1.2,sFw=0.5,sFo=0.35,sFn=0.3,sigp=0.6,sigc=0.48),
      dict(s0=2.2,sA=1.3,sG=0.9,sFw=0.0,sFo=0.35,sFn=0.3,sigp=0.35,sigc=0.28),
      dict(s0=2.2,sA=1.3,sG=1.2,sFw=0.8,sFo=0.35,sFn=0.3,sigp=0.5,sigc=0.4),
      dict(s0=1.8,sA=1.3,sG=1.0,sFw=0.65,sFo=0.35,sFn=0.3,sigp=0.4,sigc=0.32)]
for ci,H in enumerate(CFGS):
  for seed in [0,1]:
    rng=np.random.default_rng(seed)
    M=build_means(rng,H)
    G,Y=gen(rng,M,H,True); Gt,Yt=gen(rng,M,H,False)
    Ah,ah,Ch,ch=init_head(rng)
    Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,1000,2e-3,5e-4,onecycle=True)
    A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
    ph=pred(Ah,ah,Ch,ch,Gt); hacc=(ph==Yt).mean()
    uc,ud=udirs(C2)
    wch=Ah.T@uc; wcd=A2.T@uc
    wdh=Ah.T@ud; wdd=A2.T@ud
    lam_c=wch@(wcd-wch)/ (wch@wch)
    lam_d=wdh@(wdd-wdh)/ (wdh@wdh)
    ang_c=wch@wcd/np.linalg.norm(wch)/np.linalg.norm(wcd)
    ang_d=wdh@wdd/np.linalg.norm(wdh)/np.linalg.norm(wdd)
    # exact counterfactual A2' = A2 - (wcd-wch) outer uc (i.e., scale-down to healthy selector)
    E=np.outer(uc,wcd-wch)+np.outer(ud,wdd-wdh)
    A3=A2-E
    pn=pred(A3,a2,C2,c2,Gt)
    d=(pn==Yt).astype(float)-(ph==Yt).astype(float); hndx=np.isin(Yt,HND)
    print('\n## cfg%d s%d hacc=%.3f refc=%.2f'%(ci,seed,hacc,np.linalg.norm(C2[0]-C2[SUPC].mean(0))))
    print('  lam_c=%.3f lam_d=%.3f ang_c=%.3f ang_d=%.3f'%(lam_c,lam_d,ang_c,ang_d))
    print('  fc1 exact-selector-undo: g1=%.2f g2=%.2f pb %s'%(d.mean()*100,d[hndx].mean()*100,[int(round((pn[Yt==b]==b).mean()*100)) for b in range(12)]))
    # also undo a-part of fc1_b damage along u
    da_vec=a2-ah
    rho_c_from_da = da_vec@uc
    print('  rho_c(from da.u)=%.2f  rho_d=%.2f'%(da_vec@uc,da_vec@ud))
    # combined: A-undo + bias-undo along u only
    a3=a2-(da_vec@uc)*uc-(da_vec@ud)*ud
    pn=pred(A3,a3,C2,c2,Gt)
    d=(pn==Yt).astype(float)-(ph==Yt).astype(float)
    print('  +bias-undo along u: g1=%.2f g2=%.2f pb %s'%(d.mean()*100,d[hndx].mean()*100,[int(round((pn[Yt==b]==b).mean()*100)) for b in range(12)]))
    # exact full fc1 undo (ceiling)
    pn=pred(Ah,ah,C2,c2,Gt)
    d=(pn==Yt).astype(float)-(ph==Yt).astype(float)
    print('  CEIL fc1-exact-undo: g1=%.2f g2=%.2f pb %s'%(d.mean()*100,d[hndx].mean()*100,[int(round((pn[Yt==b]==b).mean()*100)) for b in range(12)]))
# REAL NET
print('\n===== REAL NET =====')
Ar=Rl['fc1_w']; ar=Rl['fc1_b']; Cr=Rl['fc2_w']; crr=Rl['fc2_b']
uc,ud=udirs(Cr)
wcd=Ar.T@uc; wdd=Ar.T@ud
print('A_d^T u_c norm=%.3f  A_d^T u_d norm=%.3f'%(np.linalg.norm(wcd),np.linalg.norm(wdd)))
hs=hound_selectors(Ar,Cr)
print('hound selector norms:',[round(float(np.linalg.norm(x)),3) for x in hs])
print('cat selector . dog selector: %.3f'%(wcd@wdd))
# alignment of cat selector with hound selectors
print('cat sel vs hound sels cos:',[round(float(wcd@x/np.linalg.norm(wcd)/np.linalg.norm(x)),2) for x in hs])
print('dog sel vs hound sels cos:',[round(float(wdd@x/np.linalg.norm(wdd)/np.linalg.norm(x)),2) for x in hs])
print('ar.u_c=%.3f ar.u_d=%.3f t_c=%.4f'%(ar@uc,ar@ud,ar@np.sign(uc)/128))
print('A_d^T u_c first 20:',wcd[:20].round(2))
print('hound sel[0] first 20:',hs[0][:20].round(2))
