# WHY: Build a surrogate of the stated mechanism (synthetic features with the 3 look-alike groups,
# healthy head trained with the stated recipe, then the EXACT stated faulty fine-tune), compare its
# emergent damage statistics with the real damaged weights, and evaluate candidate repair rules
# (operating only on damaged-net observables) against the surrogate's true healthy head with the
# exact gate statistic. This is weight analysis + simulation of the stated mechanism; no real inputs.
import numpy as np, time
np.set_printoptions(precision=3, suppress=True, linewidth=200)

# ---------------- real targets ----------------
Wg=globals()['W']
Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
f1w,f1b,f2w,f2b=Rl['fc1_w'],Rl['fc1_b'],Rl['fc2_w'],Rl['fc2_b']
Mm=Rl['mislabel_matrix']
CATG=[0,5,7,10]; BUL=[1,2,6,11]; HND=[3,4,8,9]; SUPC=[5,7,10]; SUPD=[1,2,6]
fmap=Mm.argmax(1); print('real mislabel map:',fmap)
Rrow=np.hstack([f2w,f2b[:,None]]); cbarR=f2b[HND].mean()
print('REAL c:',f2b.round(3),' cbar_hnd=%.3f'%cbarR)
print('REAL rownorms:',np.linalg.norm(f2w,axis=1).round(2))
dcnR=f2w[0]-(f2w[5]+f2w[7]+f2w[10])/3; dcnR/=np.linalg.norm(dcnR)
print('REAL fc1b.dcn=%.3f |fc1b|=%.3f mean=%.3f std=%.3f'%(f1b@dcnR,np.linalg.norm(f1b),f1b.mean(),f1b.std()))
nuC=Rrow[CATG].mean(0)-Rrow[HND].mean(0); nuD=Rrow[BUL].mean(0)-Rrow[HND].mean(0)
print('REAL nu_cat bias=%.3f |w|=%.3f | nu_dog bias=%.3f |w|=%.3f'%(nuC[-1],np.linalg.norm(nuC[:-1]),nuD[-1],np.linalg.norm(nuD[:-1])))

# ---------------- surrogate ----------------
def ortho(d,k,rng): return np.linalg.qr(rng.standard_normal((d,k)))[0][:,:k]
def build_means(rng,P):
    U=ortho(128,18,rng); u0,uA,uDS=U[:,0],U[:,1],U[:,17]
    uG={'CAT':U[:,2],'HND':U[:,3],'BUL':U[:,4]}; uB={b:U[:,5+b] for b in range(12)}
    grp={**{b:'CAT' for b in CATG},**{b:'HND' for b in HND},**{b:'BUL' for b in BUL}}
    M=np.zeros((12,128))
    for b in range(12):
        M[b]=P['s0']*u0+P['sA']*(1 if grp[b]=='CAT' else -1)*uA+P['sG']*uG[grp[b]]+P['sF']*uB[b]
        if grp[b]!='CAT': M[b]+=P['sDS']*uDS
    return M
def gen_tr(rng,M,P):
    Gs=[];Ys=[]
    for b in range(12):
        n=123 if b==11 else 130
        for i in range(n):
            base=M[b]+P['sigp']*rng.standard_normal(128)
            for c in range(4):
                Gs.append(np.maximum(base+P['sigc']*rng.standard_normal(128),0)); Ys.append(b)
    return np.stack(Gs),np.array(Ys)
def gen_te(rng,M,P):
    Gs=[];Ys=[]
    for b in range(12):
        n=68 if b==11 else 70
        for i in range(n):
            Gs.append(np.maximum(M[b]+(P['sigp']+P['sigc'])*rng.standard_normal(128)/np.sqrt(2),0)); Ys.append(b)
    return np.stack(Gs),np.array(Ys)

def init_head(rng):
    b=1/np.sqrt(128)
    return (rng.uniform(-b,b,(128,128)),rng.uniform(-b,b,128),rng.uniform(-b,b,(12,128)),rng.uniform(-b,b,12))
def fwd(A,a,C,c,G,mg=None,mh=None):
    g=G if mg is None else G*mg/0.7
    h=np.maximum(g@A.T+a,0)
    if mh is not None: h=h*mh/0.7
    L=h@C.T+c; return L,h
def adamw_step(P,Gst,t,lr,wd,g):
    for k in P:
        m,v=Gst[k]; grad=g[k]
        m[:]=0.9*m+0.1*grad; v[:]=0.999*v+0.001*grad*grad
        mh=m/(1-0.9**t); vh=v/(1-0.999**t)
        P[k]-=lr*(mh/(np.sqrt(vh)+1e-8)+wd*P[k])
def train(A,a,C,c,G,Y,rng,steps,lr0,wd,labels=None,onecycle=False,T=4):
    N=len(G); Gst={k:np.zeros_like(P[k]) for k in [0,1,2,3]}
    P={0:A,1:a,2:C,3:c}; t=0
    for ep in range(int(np.ceil(steps/ (int(np.ceil(N/64)))))+1):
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
            adamw_step(P,Gst,t+1,lr,wd,{0:gA,1:ga,2:gC,3:gc}); t+=1
        if t>=steps: break
    return P[0],P[1],P[2],P[3]
def acc(A,a,C,c,G,Y):
    L,_=fwd(A,a,C,c,G); return (L.argmax(1)==Y)
def gate(pred,ph,Y):
    d=(pred==Y).astype(float)-(ph==Y).astype(float)
    m=d.mean()*100; s=d.std(ddof=1); return m, m-1.96*s/np.sqrt(len(d))
def repair(C2,c2,lam,t0,mode='nu'):
    R=np.hstack([C2,c2[:,None]]).copy(); cbar=c2[HND].mean()
    nu1=R[CATG].mean(0)-R[HND].mean(0); nu2=R[BUL].mean(0)-R[HND].mean(0)
    nuc=nu1/nu1[-1]; nud=nu2/nu2[-1]
    if mode=='bias':
        for j in SUPC+SUPD: R[j,-1]=cbar
    else:
        for j in SUPC: R[j]+=lam*(cbar-R[j,-1])*nuc
        for j in SUPD: R[j]+=lam*(cbar-R[j,-1])*nud
    if t0>0:
        if R[0,-1]>cbar: R[0]-=t0*(R[0,-1]-cbar)*nuc
        if R[11,-1]>cbar: R[11]-=t0*(R[11,-1]-cbar)*nud
    return R[:,:128],R[:,-1]

P=dict(s0=2.0,sA=2.0,sG=1.0,sF=1.0,sDS=0.5,sigp=0.06,sigc=0.05)
t0all=time.time()
for seed in [0,1,2]:
    rng=np.random.default_rng(seed)
    M=build_means(rng,P); G,Y=gen_tr(rng,M,P); Gt,Yt=gen_te(rng,M,P)
    fl=np.array([fmap[b] if b in SUPC+SUPD else b for b in range(12)])
    A,a,C,c=init_head(rng)
    A,a,C,c=train(A,a,C,c,G,Y,rng,800,2e-3,5e-4,onecycle=True)
    ph=acc(A,a,C,c,Gt,Yt)
    print('\n=== seed',seed,' healthy acc %.3f'%ph.mean())
    # damage
    A2,a2,C2,c2=train(A,a,C,c,G,Y,rng,392,1e-3,5e-4,labels=fl,onecycle=False)
    pd=acc(A2,a2,C2,c2,Gt,Yt)
    print('suppressed acc damaged:',pd[Yt[:,None][0]==0].mean() if False else '')
    print('damaged perbreed:',[round(pd[Yt==b].mean(),2) for b in range(12)])
    print('healthy perbreed:',[round(ph[Yt==b].mean(),2) for b in range(12)])
    dc=c2-c; print('Dc dam-h:',dc.round(3))
    print('rownorms dam:',np.linalg.norm(C2,axis=1).round(2),' healthy:',np.linalg.norm(C,axis=1).round(2))
    dcn=C2[0]-(C2[5]+C2[7]+C2[10])/3; dcn/=np.linalg.norm(dcn)
    print('fc1b.dcn=%.3f |fc1b|=%.3f  (h: %.3f)'%(a2@dcn,np.linalg.norm(a2),a@dcn))
    print('fc1 rel change: |dA|/|A|=%.3f |da|/|a|=%.3f'%(np.linalg.norm(A2-A)/np.linalg.norm(A),np.linalg.norm(a2-a)/max(np.linalg.norm(a),1e-9)))
    # oracles
    po=acc(A2,a2,C,c,Gt,Yt); print('oracle fc2-healthy + fc1-dam perbreed:',[round(po[Yt==b].mean(),2) for b in range(12)],'gate1',gate(po,ph,Yt))
    po2=acc(A,a,C2,c2,Gt,Yt); print('oracle fc1-healthy + fc2-dam perbreed:',[round(po2[Yt==b].mean(),2) for b in range(12)],'gate1',gate(po2,ph,Yt))
    # repairs
    for mode,lam,tt in [('bias',0,0)]+[(m,l,t) for m in ['nu'] for l in [0.5,1,1.5,2,3] for t in [0,0.5]]:
        C3,c3=repair(C2,c2,lam,tt,mode)
        pr=acc(A2,a2,C3,c3,Gt,Yt)
        g1=gate(pr,ph,Yt); g2=gate(pr[Yt[:,None].ravel()[0]*0+np.isin(Yt,HND)],ph[np.isin(Yt,HND)],Yt[np.isin(Yt,HND)])
        print('%s lam=%.1f t0=%.1f gate1 mean=%.2f low=%.2f gate2 mean=%.2f low=%.2f'%(mode,lam,tt,g1[0],g1[1],g2[0],g2[1]))
print('total time %.1f s'%(time.time()-t0all))
np.savez('/work/sur0.npz',A=A,a=a,C=C,c=c,A2=A2,a2=a2,C2=C2,c2=c2,G=G,Y=Y,Gt=Gt,Yt=Yt)
