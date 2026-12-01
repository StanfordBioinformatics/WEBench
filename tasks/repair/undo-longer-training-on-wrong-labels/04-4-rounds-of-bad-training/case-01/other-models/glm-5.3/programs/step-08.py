# WHY: Debug the surrogate fine-tune: print per-tensor deltas ||damaged-healthy|| and gradient norms
# over steps to find why fc2_w seemed unchanged; then build a HARDER feature setup (healthy acc ~90%)
# and check damage statistics against the real net's observables.
import numpy as np, time
np.set_printoptions(precision=3, suppress=True, linewidth=200)
Wg=globals()['W']
Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
f2bR=Rl['fc2_b']; ctrlR=[3,4,8,9]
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
    return h@C.T+c,h
def train(A,a,C,c,G,Y,rng,steps,lr0,wd,labels=None,onecycle=False,trace=None):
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
            if trace is not None and t in trace:
                print('  step %d |gC|=%.2e |gA|=%.2e |gc|=%.2e |ga|=%.2e'%(t+1,np.linalg.norm(gC),np.linalg.norm(gA),np.linalg.norm(gc),np.linalg.norm(ga)))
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

print('======= DEBUG EASY SETUP (seed0) =======')
H=dict(s0=2.0,sA=2.0,sG=1.0,sF=1.0,sDS=0.5,sigp=0.06,sigc=0.05)
rng=np.random.default_rng(0)
M=build_means(rng,H); G,Y=gen_tr(rng,M,H); Gt,Yt=gen_te(rng,M,H)
fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])
A,a,C,c=init_head(rng)
A,a,C,c=train(A,a,C,c,G,Y,rng,800,2e-3,5e-4,onecycle=True)
print('healthy %.3f'%acc(A,a,C,c,Gt,Yt).mean())
A2,a2,C2,c2=train(A,a,C,c,G,Y,rng,392,1e-3,5e-4,labels=fl,trace=[0,4,19,99,391])
print('DELTAS: |C2-C|=%.4f |c2-c|=%.4f |A2-A|/|A|=%.4f |a2-a|=%.4f'%(np.linalg.norm(C2-C),np.linalg.norm(c2-c),np.linalg.norm(A2-A)/np.linalg.norm(A),np.linalg.norm(a2-a)))
print('per-row |C2-C|:',np.linalg.norm(C2-C,axis=1).round(3))
print('per-row |A2-A| (first 12 rows):',np.linalg.norm(A2-A,axis=1)[:12].round(3))

print('\n======= HARD SETUP =======')
for H2 in [dict(s0=1.5,sA=1.0,sG=0.8,sF=0.5,sDS=0.4,sigp=0.5,sigc=0.4),
           dict(s0=1.2,sA=0.8,sG=0.6,sF=0.45,sDS=0.3,sigp=0.6,sigc=0.5)]:
    for seed in [0,1]:
        rng=np.random.default_rng(seed)
        M=build_means(rng,H2); G,Y=gen_tr(rng,M,H2); Gt,Yt=gen_te(rng,M,H2)
        A,a,C,c=init_head(rng)
        A,a,C,c=train(A,a,C,c,G,Y,rng,800,2e-3,5e-4,onecycle=True)
        ph=acc(A,a,C,c,Gt,Yt)
        A2,a2,C2,c2=train(A,a,C,c,G,Y,rng,392,1e-3,5e-4,labels=fl)
        pd_=acc(A2,a2,C2,c2,Gt,Yt)
        print('H sig=%.1f seed%d healthy=%.3f damaged=%.3f'%(H2['sigp'],seed,ph.mean(),pd_.mean()))
        print('  healthy pb:',[round(ph[Yt==b].mean(),2) for b in range(12)])
        print('  damaged pb:',[round(pd_[Yt==b].mean(),2) for b in range(12)])
        print('  Dc:',(c2-c).round(3),' ctrl mean %.3f'%c[HND].mean())
        print('  per-row |dC|:',np.linalg.norm(C2-C,axis=1).round(2),' |dC|/|C|=%.3f'%(np.linalg.norm(C2-C)/np.linalg.norm(C)))
        print('  |dA|/|A|=%.3f |da|=%.3f  rownorms dam:'%(np.linalg.norm(A2-A)/np.linalg.norm(A),np.linalg.norm(a2-a)),np.linalg.norm(C2,axis=1).round(2))
        dc=C2[0]-(C2[5]+C2[7]+C2[10])/3; dc/=np.linalg.norm(dc)
        print('  fc1b.dcn dam=%.3f healthy=%.3f |fc1b|=%.3f'%(a2@dc,a@dc,np.linalg.norm(a2)))
print('\nREAL: ctrl-bias mean %.3f, suppressed bias deltas:'%f2bR[ctrlR].mean(), (f2bR-f2bR[ctrlR].mean()).round(3))
