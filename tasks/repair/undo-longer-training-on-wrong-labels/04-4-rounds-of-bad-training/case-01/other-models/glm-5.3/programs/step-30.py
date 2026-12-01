# WHY: Write module: surrogate generation + stated training + measurement of the damage mechanism
# (selector amplification lambda_c = |A_d^T u_c|/|A_h^T u_c|-1, h-damage rho, fc2 row damage along-u
# and perp, bias deltas) + repair implementations (fc1 rank-2 selector scale-down, fc2 re-leveling,
# 3-dir structural) with weight-only estimators. Saved to /work/rep.py for the driver block.
import numpy as np
mod = r'''
import numpy as np
CATG=[0,5,7,10]; BUL=[1,2,6,11]; HND=[3,4,8,9]; SUPC=[5,7,10]; SUPD=[1,2,6]
def build_means(rng,H):
    U=np.linalg.qr(rng.standard_normal((128,24)))[0][:,:24]
    u0=U[:,0]; uA=U[:,1]; uG={0:U[:,2],1:U[:,3],2:U[:,4]}
    grp={b:(0 if b in CATG else (1 if b in HND else 2)) for b in range(12)}
    M=np.zeros((12,128))
    for b in range(12):
        M[b]=H['s0']*u0+H['sA']*(1 if grp[b]==0 else -1)*uA+H['sG']*uG[grp[b]]+H['sFw']*U[:,6+b]+H['sFo']*U[:,18+(b%2)]+H['sFn']*U[:,22+(b%2)]
    return M
def gen(rng,M,H,tr):
    Gs=[]; Ys=[]
    for b in range(12):
        n=(123 if b==11 else 130) if tr else (68 if b==11 else 70)
        reps=4 if tr else 1
        for i in range(n*reps):
            base=M[b]+H['sigp']*rng.standard_normal(128)
            Gs.append(np.maximum(base+H['sigc']*rng.standard_normal(128),0)); Ys.append(b)
    return np.stack(Gs), np.array(Ys)
def init_head(rng):
    b=1/np.sqrt(128)
    return (rng.uniform(-b,b,(128,128)),rng.uniform(-b,b,128),rng.uniform(-b,b,(12,128)),rng.uniform(-b,b,12))
def fwd(A,a,C,c,G,mg=None,mh=None):
    g=G if mg is None else G*mg/0.7
    h=np.maximum(g@A.T+a,0)
    if mh is not None: h=h*mh/0.7
    return h@C.T+c, h
def train(A0,a0,C0,c0,G,Y,rng,steps,lr0,wd,labels=None,onecycle=False):
    A=A0.copy(); a=a0.copy(); C=C0.copy(); c=c0.copy()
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
            L,h=fwd(A,a,C,c,Gb,mg,mh); L=L-L.max(1,keepdims=True)
            pr=np.exp(L); pr/=pr.sum(1,keepdims=True)
            d=(pr-T2)/len(idx)
            gC=d.T@h; gc=d.sum(0)
            back=(d@C)*(h>0)*mh/0.7
            ga=back.sum(0); gA=back.T@(Gb*mg/0.7)
            lr=lr0
            if onecycle:
                fr=t/steps
                lr=lr0*(min(1,fr/0.3))*(0.5*(1+np.cos(np.pi*max(0.0,fr-0.3)/0.7)))*0.95+lr0*0.05
            for k in [0,1,2,3]:
                m,v=Gst[k]; grad=[gA,ga,gC,gc][k]
                m[:]=0.9*m+0.1*grad; v[:]=0.999*v+0.001*grad*grad
                mhat=m/(1-0.9**(t+1)); vhat=v/(1-0.999**(t+1))
                PP[k][:]-=lr*(mhat/(np.sqrt(vhat)+1e-8)+wd*PP[k])
            t+=1
        if t>=steps: break
    return A,a,C,c
def pred(A,a,C,c,G):
    L,_=fwd(A,a,C,c,G); return L.argmax(1)
def gstat(pn,ph,Y):
    d=(pn==Y).astype(float)-(ph==Y).astype(float)
    m=d.mean()*100; s=d.std(ddof=1); return m, m-1.96*s/np.sqrt(len(d))
def udirs(C):
    dc=C[0]-C[SUPC].mean(0); uc=dc/np.linalg.norm(dc)
    dd=C[11]-C[SUPD].mean(0); ud=dd/np.linalg.norm(dd)
    return uc, ud
def selectors(A,C):
    uc,ud=udirs(C)
    return A.T@uc, A.T@ud
def hound_selectors(A,C):
    out=[]
    for j,k in [(3,4),(3,8),(3,9),(4,8),(4,9),(8,9)]:
        v=C[j]-C[k]; v=v/np.linalg.norm(v)
        out.append(A.T@v)
    return out
def repair_fc1_scaledown(A,a,C,c,kc,kd):
    uc,ud=udirs(C)
    wc=A.T@uc; wd=A.T@ud
    E=-kc*np.outer(uc,wc)-kd*np.outer(ud,wd)
    return A+E, a
def repair_fc2_relevel(C,c,K,biasfix):
    uc,ud=udirs(C)
    cbar=c[HND].mean()
    C2=C.copy(); c2=c.copy()
    for grp,sup,anc,u in [(CATG,SUPC,0,uc),(BUL,SUPD,11,ud)]:
        for j in sup:
            d=cbar-c[j]
            C2[j]+=K*d*u
        da=cbar-c[anc]
        C2[anc]+=K*da*u
        if biasfix:
            for j in sup: c2[j]=cbar
            c2[anc]=cbar
    return C2,c2
'''
open('/work/rep.py','w').write(mod)
print('module written, lines:', mod.count(chr(10)))
