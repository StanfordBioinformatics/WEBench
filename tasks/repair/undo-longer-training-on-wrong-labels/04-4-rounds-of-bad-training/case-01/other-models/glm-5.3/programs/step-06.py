# WHY: Same surrogate pipeline as before, with the variable-shadowing bug fixed (local parameter dict
# renamed PP). It builds synthetic features with the 3 look-alike groups, trains the healthy head with
# the stated recipe, applies the exact stated faulty fine-tune, and evaluates repair rules.
import numpy as np, time
np.set_printoptions(precision=3, suppress=True, linewidth=200)
Wg=globals()['W']
Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
f1w,f1b,f2w,f2b=Rl['fc1_w'],Rl['fc1_b'],Rl['fc2_w'],Rl['fc2_b']
CATG=[0,5,7,10]; BUL=[1,2,6,11]; HND=[3,4,8,9]; SUPC=[5,7,10]; SUPD=[1,2,6]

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
    L=h@C.T+c; return L,h
def train(A,a,C,c,G,Y,rng,steps,lr0,wd,labels=None,onecycle=False):
    PP={0:A,1:a,2:C,3:c}; N=len(G)
    Gst={k:np.zeros_like(PP[k]) for k in [0,1,2,3]}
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
    return PP[0],PP[1],PP[2],PP[3]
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

H=dict(s0=2.0,sA=2.0,sG=1.0,sF=1.0,sDS=0.5,sigp=0.06,sigc=0.05)
t0all=time.time()
for seed in [0,1,2]:
    rng=np.random.default_rng(seed)
    M=build_means(rng,H); G,Y=gen_tr(rng,M,H); Gt,Yt=gen_te(rng,M,H)
    fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])
    A,a,C,c=init_head(rng)
    A,a,C,c=train(A,a,C,c,G,Y,rng,800,2e-3,5e-4,onecycle=True)
    ph=acc(A,a,C,c,Gt,Yt)
    print('\n=== seed',seed,' healthy acc %.3f'%ph.mean(),' perbreed:',[round(ph[Yt==b].mean(),2) for b in range(12)])
    A2,a2,C2,c2=train(A,a,C,c,G,Y,rng,392,1e-3,5e-4,labels=fl,onecycle=False)
    pd_=acc(A2,a2,C2,c2,Gt,Yt)
    print('damaged perbreed:',[round(pd_[Yt==b].mean(),2) for b in range(12)],'overall %.3f'%pd_.mean())
    print('c dam:',c2.round(3),' c healthy:',c.round(3))
    print('rownorms dam:',np.linalg.norm(C2,axis=1).round(2),' healthy:',np.linalg.norm(C,axis=1).round(2))
    dc=C2[0]-(C2[5]+C2[7]+C2[10])/3; dc/=np.linalg.norm(dc)
    print('fc1b.dcn=%.3f |fc1b|=%.3f (healthy %.3f)'%(a2@dc,np.linalg.norm(a2),a@dc))
    print('fc1 rel: |dA|/|A|=%.3f'%(np.linalg.norm(A2-A)/np.linalg.norm(A)))
    po=acc(A2,a2,C,c,Gt,Yt); print('ORACLE fc2healthy:',[round(po[Yt==b].mean(),2) for b in range(12)],'gate',gate(po,ph,Yt))
    po2=acc(A,a,C2,c2,Gt,Yt); print('ORACLE fc1healthy:',[round(po2[Yt==b].mean(),2) for b in range(12)],'gate',gate(po2,ph,Yt))
    for mode,lam,tt in [('bias',0,0)]+[(m,l,t) for m in ['nu'] for l in [0.5,1,1.5,2,3] for t in [0,0.5]]:
        C3,c3=repair(C2,c2,lam,tt,mode)
        pr=acc(A2,a2,C3,c3,Gt,Yt)
        g1=gate(pr,ph,Yt); hnd=np.isin(Yt,HND)
        g2=gate(pr[hnd],ph[hnd],Yt[hnd])
        print('%s lam=%.1f t0=%.1f g1 mean=%.2f low=%.2f | g2 mean=%.2f low=%.2f'%(mode,lam,tt,g1[0],g1[1],g2[0],g2[1]))
    if seed==0: np.savez('/work/sur0.npz',A=A,a=a,C=C,c=c,A2=A2,a2=a2,C2=C2,c2=c2,G=G,Y=Y,Gt=Gt,Yt=Yt)
print('total %.1f s'%(time.time()-t0all))
