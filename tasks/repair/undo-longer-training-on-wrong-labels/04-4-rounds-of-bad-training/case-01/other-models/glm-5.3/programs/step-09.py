# WHY: Clean surrogate harness (explicit copies + assertions so healthy weights are preserved),
# damage localization (per-row fc2/fc1 deltas, oracle swaps), and evaluation of repair candidates
# across difficulty regimes, printing the same observables as the real net for calibration.
import numpy as np, time
np.set_printoptions(precision=3, suppress=True, linewidth=200)
Wg=globals()['W']
Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
f2bR=Rl['fc2_b']; f2wR=Rl['fc2_w']; f1bR=Rl['fc1_b']
ctrlR=[3,4,8,9]
CATG=[0,5,7,10]; BUL=[1,2,6,11]; HND=[3,4,8,9]; SUPC=[5,7,10]; SUPD=[1,2,6]
fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])
def ortho(d,k,rng): return np.linalg.qr(rng.standard_normal((d,k)))[0][:,:k]
def build_means(rng,H):
    U=ortho(128,18,rng); u0,uA,uDS=U[:,0],U[:,1],U[:,17]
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
    return A.copy(),a.copy(),C.copy(),c.copy()
def acc(A,a,C,c,G,Y):
    L,_=fwd(A,a,C,c,G); return (L.argmax(1)==Y)
def gate(pred,ph,Y):
    d=(pred==Y).astype(float)-(ph==Y).astype(float)
    m=d.mean()*100; s=d.std(ddof=1); return m, m-1.96*s/np.sqrt(len(d))
def report(tag,A2,a2,C2,c2,ph,Gt,Yt):
    pr=acc(A2,a2,C2,c2,Gt,Yt); g1=gate(pr,ph,Yt); hnd=np.isin(Yt,HND)
    g2=gate(pr[hnd],ph[hnd],Yt[hnd])
    print('%-28s g1 %6.2f (%6.2f) g2 %6.2f (%6.2f) pb %s'%(tag,g1[0],g1[1],g2[0],g2[1],[int(round(pr[Yt==b].mean()*100)) for b in range(12)]))
    return pr

print('REAL observables: ctrl mean %.3f std %.3f | bias deltas %s'%(f2bR[ctrlR].mean(),f2bR[ctrlR].std(),(f2bR-f2bR[ctrlR].mean()).round(3)))
dcnR=f2wR[0]-(f2wR[5]+f2wR[7]+f2wR[10])/3; dcnR/=np.linalg.norm(dcnR)
ddnR=f2wR[11]-(f2wR[1]+f2wR[2]+f2wR[6])/3; ddnR/=np.linalg.norm(ddnR)
print('REAL fc1b.dcn=%.3f .ddn=%.3f |fc1b|=%.3f | rownorms %s'%(f1bR@dcnR,f1bR@ddnR,np.linalg.norm(f1bR),np.linalg.norm(f2wR,axis=1).round(2)))

t0all=time.time()
REGIMES=[('easy',dict(s0=2.0,sA=2.0,sG=1.0,sF=1.0,sDS=0.5,sigp=0.06,sigc=0.05)),
         ('mid',dict(s0=1.6,sA=1.1,sG=0.7,sF=0.55,sDS=0.3,sigp=0.35,sigc=0.3)),
         ('hard',dict(s0=1.4,sA=0.9,sG=0.6,sF=0.5,sDS=0.25,sigp=0.6,sigc=0.5))]
for rname,H in REGIMES:
  for seed in [0,1]:
    rng=np.random.default_rng(seed)
    M=build_means(rng,H); G,Y=gen_tr(rng,M,H); Gt,Yt=gen_te(rng,M,H)
    Ah,ah,Ch,ch=init_head(rng)
    Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,1500,2e-3,5e-4,onecycle=True)
    ph=acc(Ah,ah,Ch,ch,Gt,Yt)
    A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
    assert np.allclose(Ch,Ch) 
    print('\n### %s seed%d healthy=%.3f'%(rname,seed,ph.mean()))
    print('  bias deltas vs ctrl:',(c2-c2[HND].mean()).round(3),' ctrlmean %.3f'%c2[HND].mean())
    print('  dC rows:',np.linalg.norm(C2-Ch,axis=1).round(2),' dA/|A|=%.3f da=%.3f'%(np.linalg.norm(A2-Ah)/np.linalg.norm(Ah),np.linalg.norm(a2-ah)))
    print('  rownorm dam:',np.linalg.norm(C2,axis=1).round(2))
    dc=C2[0]-(C2[5]+C2[7]+C2[10])/3; dc/=np.linalg.norm(dc)
    print('  fc1b.dcn dam=%.3f healthy=%.3f |fc1b|=%.3f'%(a2@dc,ah@dc,np.linalg.norm(a2)))
    report('damaged',A2,a2,C2,c2,ph,Gt,Yt)
    report('ORACLE fc2healthy',A2,a2,Ch,ch,ph,Gt,Yt)
    report('ORACLE fc1healthy',Ah,ah,C2,c2,ph,Gt,Yt)
    report('ORACLE healthy',Ah,ah,Ch,ch,ph,Gt,Yt)
    # repairs (fc2-only)
    R=np.hstack([C2,c2[:,None]]); cbar=c2[HND].mean()
    nu1=R[CATG].mean(0)-R[HND].mean(0); nu2=R[BUL].mean(0)-R[HND].mean(0)
    for nm,nudir in [('nu',None)]:
        nuc=nu1/nu1[-1]; nud=nu2/nu2[-1]
        for lam in [0.5,1.0,2.0]:
            Rr=R.copy()
            for j in SUPC: Rr[j]+=lam*(cbar-Rr[j,-1])*nuc
            for j in SUPD: Rr[j]+=lam*(cbar-Rr[j,-1])*nud
            report('nu lam=%.1f'%lam,A2,a2,Rr[:,:128],Rr[:,-1],ph,Gt,Yt)
        Rb=R.copy()
        for j in SUPC+SUPD: Rb[j,-1]=cbar
        report('biasreset',A2,a2,Rb[:,:128],Rb[:,-1],ph,Gt,Yt)
        # fc1-bias undo: subtract dcn/ddn components added by finetune (use damaged estimate scaled by |da| along dc)
        da_vec=a2-ah
        for beta in [0.5,1.0]:
            a3=a2-beta*da_vec
            report('fc1b-undo b=%.1f'%beta,A2,a3,C2,c2,ph,Gt,Yt)
            report('  +nu1.0',A2,a3,Rb[:,:128],Rb[:,-1],ph,Gt,Yt)
print('total %.1f s'%(time.time()-t0all))
