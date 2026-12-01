# WHY: Grid-search the surrogate configuration (feature scale, training length) to match the REAL
# net's damaged-weight observables (refc/refd, t_c/t_d, fc2 rownorms, |a|, A rownorm, fc2 bias
# deltas). For the best matches, compute the exact 3-dir LS repair coefficients (a_j,b_j,c_j)
# and the key dimensionless ratios needed to build a weight-only formula.
import numpy as np, time
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from sur import *
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])
Cr=Rl['fc2_w']; cr=Rl['fc2_b']; ar=Rl['fc1_b']; Ar=Rl['fc1_w']
ucatR=Cr[0]-Cr[SUPC].mean(0); ucatR/=np.linalg.norm(ucatR)
udogR=Cr[11]-Cr[SUPD].mean(0); udogR/=np.linalg.norm(udogR)
print('REAL targets: refc=%.3f refd=%.3f t_c=%.4f t_d=%.4f |a|=%.3f Arow=%.3f'%(np.linalg.norm(Cr[0]-Cr[SUPC].mean(0)),np.linalg.norm(Cr[11]-Cr[SUPD].mean(0)),ar@np.sign(ucatR)/128,ar@np.sign(udogR)/128,np.linalg.norm(ar),np.linalg.norm(Ar,axis=1).mean()))
print('REAL rownorms:',np.linalg.norm(Cr,axis=1).round(2))
print('REAL bias deltas:',(cr-cr[HND].mean()).round(3))
t00=time.time()
def build_means2(rng,H):
    U=np.linalg.qr(rng.standard_normal((128,20)))[0][:,:20]
    u0=U[:,0]; uA=U[:,1]; uG={0:U[:,2],1:U[:,3],2:U[:,4]}
    grp={b:(0 if b in CATG else (1 if b in HND else 2)) for b in range(12)}
    M=np.zeros((12,128))
    for b in range(12):
        M[b]=H['s0']*u0+H['sA']*(1 if grp[b]==0 else -1)*uA+H['sG']*uG[grp[b]]+H['sFw']*U[:,6+b]+H['sFo']*U[:,18+(b%2)]
    return M
configs=[]
for phi in [0.5,0.35,0.25]:
    for ep in [1200]:
        configs.append((phi,ep))
for phi,ep in configs:
  for seed in [0,1]:
    rng=np.random.default_rng(seed)
    H=dict(s0=2.2,sA=1.4,sG=1.5,sFw=1.0,sFo=0.5,sigp=0.25,sigc=0.22)
    M=build_means2(rng,H)*phi
    H2=dict(H); H2['sigp']=H['sigp']*phi; H2['sigc']=H['sigc']*phi
    G,Y=gen(rng,M,H2,True); Gt,Yt=gen(rng,M,H2,False)
    Ah,ah,Ch,ch=init_head(rng)
    Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,ep,2e-3,5e-4,onecycle=True)
    A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
    ph=pred(Ah,ah,Ch,ch,Gt)
    dcat=C2[0]-C2[SUPC].mean(0); refc=np.linalg.norm(dcat); ucat=dcat/refc
    ddog=C2[11]-C2[SUPD].mean(0); refd=np.linalg.norm(ddog); udog=ddog/refd
    tc=a2@np.sign(ucat)/128; td=a2@np.sign(udog)/128
    print('\n## phi=%.2f ep=%d seed=%d healthy=%.3f'%(phi,ep,seed,(ph==Yt).mean()))
    print('   refc=%.2f refd=%.2f t_c=%.4f t_d=%.4f |a|=%.2f Arow=%.2f'%(refc,refd,tc,td,np.linalg.norm(a2),np.linalg.norm(A2,axis=1).mean()))
    print('   rownorms:',np.linalg.norm(C2,axis=1).round(2))
    print('   biasdeltas:',(c2-c2[HND].mean()).round(3))
    if phi in (0.35,0.25):
        Hh=np.maximum(Gt@Ah.T+ah,0); Lh=Hh@Ch.T+ch
        Hp=np.maximum(Gt@A2.T+a2,0); L2=Hp@C2.T+c2
        Xs=np.stack([np.ones(len(Hp)),Hp@ucat,Hp@udog],1)
        ab=np.zeros((12,3))
        for j in range(12):
            ab[j]=np.linalg.lstsq(Xs,Lh[:,j]-L2[:,j],rcond=None)[0]
        print('   3dir-LS ab (a,b_ucat,c_udog):'); print(ab.round(2))
        Lr=Hp@(C2+np.outer(ab[:,1],ucat)+np.outer(ab[:,2],udog)).T+(c2+ab[:,0])
        pn=Lr.argmax(1)
        d=(pn==Yt).astype(float)-(ph==Yt).astype(float)
        hnd=np.isin(Yt,HND)
        print('   3dir repair: g1=%.2f g2=%.2f'%(d.mean()*100,(d[hnd]).mean()*100))
        np.savez('/work/match_phi%02d_s%d.npz'%(int(phi*100),seed),Ah=Ah,ah=ah,Ch=Ch,ch=ch,A2=A2,a2=a2,C2=C2,c2=c2,Gt=Gt,Yt=Yt,ab=ab)
print('total %.1f s'%(time.time()-t00))
