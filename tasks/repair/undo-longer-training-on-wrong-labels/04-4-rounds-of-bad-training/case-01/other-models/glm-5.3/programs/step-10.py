# WHY: (A) Real-weight placebo diagnostics: fc1_b projections on cat/dog vs unaffected hound
# contrasts (healthy baseline) to isolate the damage. (B) Surrogate of the stated procedure with
# g-scale tuned to match real weight statistics; measure the exact damage decomposition (Delta A,
# Delta a, Delta C, Delta c vs true group-mean features) and test weight-only estimators of the
# damage factors, plus ceilings (exact/rank-2 undo) and a first practical recipe, all vs the gate.
import numpy as np, time
np.set_printoptions(precision=3, suppress=True, linewidth=200)
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
C_R=Rl['fc2_w']; c_R=Rl['fc2_b']; A_R=Rl['fc1_w']; a_R=Rl['fc1_b']
CATG=[0,5,7,10]; BUL=[1,2,6,11]; HND=[3,4,8,9]; SUPC=[5,7,10]; SUPD=[1,2,6]
print('=== PART A: real fc1_b placebo diagnostics ===')
def contrasts(C):
    d={}
    d['cat']=C[0]-C[SUPC].mean(0); d['dog']=C[11]-C[SUPD].mean(0)
    for i,h in enumerate(HND): d['hnd%d'%h]=C[h]-C[[x for x in HND if x!=h]].mean(0)
    d['hndgrp']=C[HND].mean(0)-np.delete(C,HND,axis=0).mean(0)
    d['catgrp']=C[CATG].mean(0)-np.delete(C,CATG,axis=0).mean(0)
    d['doggrp']=C[BUL].mean(0)-np.delete(C,BUL,axis=0).mean(0)
    return d
D=contrasts(C_R)
for k,v in D.items():
    u=v/np.linalg.norm(v)
    print('%8s |u|=%5.2f  a.u=%7.3f  a.sign(u)=%7.3f  mean(a*sign)=%6.4f'%(k,np.linalg.norm(v),a_R@u,a_R@np.sign(u),a_R@np.sign(u)/128))
rng=np.random.default_rng(0)
proj=[a_R@(rng.standard_normal(128)/np.sqrt(128)) for _ in range(200)]
print('random-unit projections: mean %.3f std %.3f'%(np.mean(proj),np.std(proj)))
signproj=[a_R@np.sign(rng.standard_normal(128)) for _ in range(200)]
print('random-sign dot: mean %.3f std %.3f'%(np.mean(signproj),np.std(signproj)))

print('\n=== PART B: surrogate with damage decomposition ===')
def ortho(d,k,rng): return np.linalg.qr(rng.standard_normal((d,k)))[0][:,:k]
def build_means(rng,H):
    U=ortho(128,18,rng)
    u0,uA,uDS=U[:,0],U[:,1],U[:,17]
    uG={'CAT':U[:,2],'HND':U[:,3],'BUL':U[:,4]}; uB={b:U[:,5+b] for b in range(12)}
    grp={**{b:'CAT' for b in CATG},**{b:'HND' for b in HND},**{b:'BUL' for b in BUL}}
    M=np.zeros((12,128))
    for b in range(12):
        M[b]=H['s0']*u0+H['sA']*(1 if grp[b]=='CAT' else -1)*uA+H['sG']*uG[grp[b]]+H['sF']*uB[b]
        if grp[b]!='CAT': M[b]+=H['sDS']*uDS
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
    for b in range(12):
        n=68 if b==11 else 70
        for i in range(n):
            Gs.append(np.maximum(M[b]+(H['sigp']+H['sigc'])*rng.standard_normal(128)/np.sqrt(2),0)); Ys.append(b)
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
def acc(A,a,C,c,G,Y):
    L,_=fwd(A,a,C,c,G); return (L.argmax(1)==Y)
def gate(pred,ph,Y):
    d=(pred==Y).astype(float)-(ph==Y).astype(float)
    m=d.mean()*100; s=d.std(ddof=1); return m, m-1.96*s/np.sqrt(len(d))
def rep(tag,A,a,C,c,ph,Gt,Yt):
    pr=acc(A,a,C,c,Gt,Yt); g1=gate(pr,ph,Yt); hnd=np.isin(Yt,HND)
    g2=gate(pr[hnd],ph[hnd],Yt[hnd])
    print('%-34s g1 %7.2f (%7.2f) g2 %6.2f pb %s'%(tag,g1[0],g1[1],g2[0],[int(round(pr[Yt==b].mean()*100)) for b in range(12)]))
    return pr
fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])
Hbase=dict(s0=2.0,sA=1.6,sG=1.1,sF=0.55,sDS=0.4,sigp=0.30,sigc=0.25)
t00=time.time()
for phi in [0.6,0.35]:
  for seed in [0]:
    rng=np.random.default_rng(seed)
    H=dict(Hbase); 
    M0=build_means(rng,H); 
    M=M0*phi; H2=dict(H); H2['sigp']=H['sigp']*phi; H2['sigc']=H['sigc']*phi
    G,Y=gen_tr(rng,M,H2); Gt,Yt=gen_te(rng,M,H2)
    Ah,ah,Ch,ch=init_head(rng)
    Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,750,2e-3,5e-4,onecycle=True)
    A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
    ph=acc(Ah,ah,Ch,ch,Gt,Yt)
    print('\n### phi=%.2f seed%d  healthy=%.3f  (real target ~0.8?)'%(phi,seed,ph.mean()))
    print('  |C|rows:',np.linalg.norm(C2,axis=1).round(2),' (real:',np.linalg.norm(C_R,axis=1).round(2),')')
    print('  c dam:',c2.round(3),'  ctrl mean %.3f std %.3f (real 0.028/0.023)'%(c2[HND].mean(),c2[HND].std()))
    print('  |a|=%.2f (real 0.72)  A rownorm=%.2f (real 0.77)'%(np.linalg.norm(a2),np.linalg.norm(A2,axis=1).mean()))
    Dd=contrasts(C2); dcn=Dd['cat']/np.linalg.norm(Dd['cat']); ddn=Dd['dog']/np.linalg.norm(Dd['dog'])
    print('  a2.dcn=%.3f (real 0.332)  a2.sign(dcn)/128=%.4f (real 0.0311)  a2.ddn=%.3f (real 0.302)'%(a2@dcn,a2@np.sign(dcn)/128,a2@ddn))
    print('  a_h.dcn=%.3f  a_h.sign(dcn)/128=%.4f  [healthy baseline]'%(ah@dcn,ah@np.sign(dcn)/128))
    Dh=contrasts(Ch); print('  placebo hnd0: a2.sign/128=%.4f  catgrp: %.4f  doggrp: %.4f'%((a2@np.sign(Dd['hnd3']/np.linalg.norm(Dd['hnd3'])))/128,(a2@np.sign(Dd['catgrp']/np.linalg.norm(Dd['catgrp'])))/128,(a2@np.sign(Dd['doggrp']/np.linalg.norm(Dd['doggrp'])))/128))
    rep('damaged',A2,a2,C2,c2,ph,Gt,Yt)
    # true group means
    kcat=G[Y==0].mean(0)+0*1; kcat=(G[np.isin(Y,CATG)].mean(0)); kdog=G[np.isin(Y,BUL)].mean(0)
    hcat_d=np.maximum(Gt[np.isin(Yt,CATG)]@A2.T+a2,0).mean(0); hcat_h=np.maximum(Gt[np.isin(Yt,CATG)]@Ah.T+ah,0).mean(0)
    print('  |kcat|=%.2f |kdog|=%.2f |hcat_d|=%.2f |hcat_h|=%.2f'%(np.linalg.norm(kcat),np.linalg.norm(kdog),np.linalg.norm(hcat_d),np.linalg.norm(hcat_h)))
    # damage decomposition
    dA=A2-Ah; da=a2-ah; dC=C2-Ch; dc=c2-ch
    print('  |dA|/|A|=%.3f |da|=%.3f |dC|/|C|=%.3f'%(np.linalg.norm(dA)/np.linalg.norm(Ah),np.linalg.norm(da),np.linalg.norm(dC)/np.linalg.norm(Ch)))
    print('  da: cos sign(dcn)=%.3f cos sign(ddn)=%.3f  proj dcn=%.3f  |da|=%.3f'%(da@np.sign(dcn)/np.linalg.norm(da)/np.sqrt(128)*np.sqrt(128),da@np.sign(ddn)/np.linalg.norm(da),da@dcn,np.linalg.norm(da)))
    sc=da@np.sign(dcn)/128; sd=da@np.sign(ddn)/128
    print('  da sign-coeffs: cat %.4f dog %.4f  => da ~ sc*sign(dcn)+sd*sign(ddn) ?'%(sc,sd))
    resid=da-sc*np.sign(dcn)-sd*np.sign(ddn); print('  residual |.|/|da|=%.3f'%(np.linalg.norm(resid)/np.linalg.norm(da)))
    U_,S_,Vt_=np.linalg.svd(dA,full_matrices=False)
    print('  dA sv:',S_[:6].round(2))
    for i in range(4):
        print('   dA[%d] s=%.2f  |cos(l,dcn)|=%.2f |cos(l,ddn)|=%.2f |cos(r,kcat)|=%.2f |cos(r,kdog)|=%.2f |cos(r,sign(kcat))|=%.2f'%(i,S_[i],abs(U_[:,i]@dcn),abs(U_[:,i]@ddn),abs(Vt_[i]@kcat/np.linalg.norm(kcat)),abs(Vt_[i]@kdog/np.linalg.norm(kdog)),abs(Vt_[i]@np.sign(kcat))/np.linalg.norm(np.sign(kcat))))
    # fc2 row damage
    for j in [0,5,7,10,1,11]:
        hj=np.maximum(Gt[Yt==j]@A2.T+a2,0).mean(0)
        print('  j=%2d |dCj|=%.3f |dcj|=%.3f ratio=%.2f cos(dCj,hj)=%.3f cos(dCj,hcat)=%.3f'%(j,np.linalg.norm(dC[j]),abs(dc[j]),np.linalg.norm(dC[j])/max(abs(dc[j]),1e-9),dC[j]@hj/np.linalg.norm(dC[j])/np.linalg.norm(hj),dC[j]@hcat_d/np.linalg.norm(dC[j])/np.linalg.norm(hcat_d)))
    # estimators of hcat / kcat
    for nm,hdest in [('ReLU(dcn)',np.maximum(Dd['cat'],0)),('dcn',Dd['cat'])]:
        hd=hdest/np.linalg.norm(hdest)
        print('  hest %s: cos(hcat_d)=%.3f cos(hcat_h)=%.3f'%(nm,hd@hcat_d/np.linalg.norm(hcat_d),hd@hcat_h/np.linalg.norm(hcat_h)))
    hd=np.maximum(Dd['cat'],0); hd/=np.linalg.norm(hd)
    for s in [1,2,4,8,16]:
        kest=np.linalg.pinv(A2)@(s*hd-a2)
        kest2=A2.T@(s*hd)
        print('  s=%2d cos(kest,kcat)=%.3f |kest|=%.2f (|kcat|=%.2f)  cos(Akest,Akcat)=%.3f   [A^T variant cos=%.3f]'%(s,kest@kcat/np.linalg.norm(kest)/np.linalg.norm(kcat),np.linalg.norm(kest),np.linalg.norm(kcat),(A2@kest)@(A2@kcat)/np.linalg.norm(A2@kest)/np.linalg.norm(A2@kcat),kest2@kcat/np.linalg.norm(kest2)/np.linalg.norm(kcat)))
    # ceilings
    rep('CEIL exact-undo(A,a,C,c)',Ah,ah,Ch,ch,ph,Gt,Yt)
    # rank-2 undo of dA using TRUE top-2 svd + true da
    r=2; A3=A2-(U_[:,:r]*S_[:r])@Vt_[:r]; rep('CEIL rank2-dA-undo + true da',A3,a2-da,C2,c2,ph,Gt,Yt)
    # practical: sign-based da estimate, kest from pinv with s chosen
    dac=sc*np.sign(dcn); dad=sd*np.sign(ddn)
    A4=A2.copy(); a4=a2-dac-dad
    # fit omega by regression against true damage? use true omega measure:
    # h-damage along u for cat photos: measure omega_true = <dA@g+da, dcn>/<da_part, (kcat@g)> style; skip fit, try omega grid
    for om in [0.5,1,2]:
        Ap=A2-np.outer(dac,om*kest/np.linalg.norm(kest)*np.linalg.norm(kcat))-np.outer(dad,om*np.linalg.pinv(A2)@(8*hd-a2)*0+0)  # placeholder dog
        rep('prac sign-undo om=%.1f (partial)'%om,Ap,a4,C2,c2,ph,Gt,Yt)
    np.savez('/work/sur_phi%02d_s%d.npz'%(int(phi*100),seed),Ah=Ah,ah=ah,Ch=Ch,ch=ch,A2=A2,a2=a2,C2=C2,c2=c2,G=G,Y=Y,Gt=Gt,Yt=Yt,kcat=kcat,kdog=kdog)
print('total %.1f s'%(time.time()-t00))
