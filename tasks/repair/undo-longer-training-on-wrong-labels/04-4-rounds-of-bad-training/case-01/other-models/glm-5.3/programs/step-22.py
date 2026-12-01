# WHY: Save the surrogate harness as a reusable module, then decompose the logit damage
# Delta L_j(breed) into (Delta C)h + C(Delta h) + Delta c parts, measure the per-photo
# variability of the h-damage along the group directions, and test ORACLE repairs
# (bias-compensation using true delta_h, fc1 exact undo, row edits) to find what info a
# passing repair really needs.
import numpy as np, time
np.set_printoptions(precision=3, suppress=True, linewidth=200)
src = r'''
import numpy as np
CATG=[0,5,7,10]; BUL=[1,2,6,11]; HND=[3,4,8,9]; SUPC=[5,7,10]; SUPD=[1,2,6]
def build_means(rng,H):
    U=np.linalg.qr(rng.standard_normal((128,20)))[0][:,:20]
    u0=U[:,0]; uA=U[:,1]; uG={0:U[:,2],1:U[:,3],2:U[:,4]}
    grp={b:(0 if b in CATG else (1 if b in HND else 2)) for b in range(12)}
    M=np.zeros((12,128))
    for b in range(12):
        M[b]=H['s0']*u0+H['sA']*(1 if grp[b]==0 else -1)*uA+H['sG']*uG[grp[b]]+H['sFw']*U[:,6+b]+H['sFo']*U[:,18+(b%2)]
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
'''
open('/work/sur.py','w').write(src)
import sys; sys.path.insert(0,'/work')
from sur import *
Wg=globals()['W']; Rl={k:np.asarray(Wg[k]) for k in Wg.keys()}
fl=np.array([Rl['mislabel_matrix'].argmax(1)[b] if b in SUPC+SUPD else b for b in range(12)])
t00=time.time()
H=dict(s0=2.2,sA=1.4,sG=1.5,sFw=1.0,sFo=0.5,sigp=0.25,sigc=0.22)
for seed in [0,1]:
    rng=np.random.default_rng(seed)
    M=build_means(rng,H); G,Y=gen(rng,M,H,True); Gt,Yt=gen(rng,M,H,False)
    Ah,ah,Ch,ch=init_head(rng)
    Ah,ah,Ch,ch=train(Ah,ah,Ch,ch,G,Y,rng,1500,2e-3,5e-4,onecycle=True)
    A2,a2,C2,c2=train(Ah,ah,Ch,ch,G,Y,rng,392,1e-3,5e-4,labels=fl)
    ph=pred(Ah,ah,Ch,ch,Gt)
    print('\n### seed%d healthy=%.3f'%(seed,(ph==Yt).mean()))
    dcat=C2[0]-C2[SUPC].mean(0); ucat=dcat/np.linalg.norm(dcat)
    ddog=C2[11]-C2[SUPD].mean(0); udog=ddog/np.linalg.norm(ddog)
    _,hd=fwd(A2,a2,C2,c2,Gt); _,hh=fwd(Ah,ah,Ch,ch,Gt)
    Dh=hd-hh
    # per-photo variability of Dh along u
    for nm,ix in [('cat',np.isin(Yt,CATG)),('dog',np.isin(Yt,BUL)),('hnd',np.isin(Yt,HND))]:
        p1=Dh[ix]@ucat; p2=Dh[ix]@udog
        print('  %s: D(ucat) mean %.2f std %.2f | D(udog) mean %.2f std %.2f | |Dh| mean %.2f'%(nm,p1.mean(),p1.std(),p2.mean(),p2.std(),np.linalg.norm(Dh[ix],axis=1).mean()))
    # decomposition of DeltaL for photos of each breed, per class
    dC=C2-Ch; dc_=c2-ch
    print('  DeltaL decomposition (rows: photo breed; cols: class) - mean over photos')
    for b in [0,5,1,11,3]:
        ix=(Yt==b)
        T1=(dC@hh[ix].T).T   # (DeltaC) h_health
        T2=(Ch@Dh[ix].T).T   # C_health (Delta h)
        T3=dc_[None,:].repeat(ix.sum(),0)
        tot=T1+T2+T3
        print('  breed %2d: tot[:4]  %s'%(b,tot.mean(0).round(2)))
        print('           T1(dC h) %s'%(T1.mean(0).round(2)))
        print('           T2(C Dh) %s'%(T2.mean(0).round(2)))
        print('           T3(dc)   %s'%(T3.mean(0).round(2)))
    # ORACLE repairs
    hnd=np.isin(Yt,HND)
    # (a) exact fc1 undo
    pn=pred(Ah,ah,C2,c2,Gt); print('  ORACLE fc1-undo: g1 %.2f g2 %.2f pb %s'%(gstat(pn,ph,Yt)[0],gstat(pn[hnd],ph[hnd],Yt[hnd])[0],[int(round((pn[Yt==b]==b).mean()*100)) for b in range(12)]))
    # (b) fc2-only: bias compensation with true delta_h per class-type
    dcatm=Dh[np.isin(Yt,CATG)].mean(0); ddogm=Dh[np.isin(Yt,BUL)].mean(0)
    c3=c2.copy()
    for j in range(12):
        d = dcatm if j in CATG else ddogm
        c3[j]=c2[j]-C2[j]@d
    pn=pred(A2,a2,C2,c3,Gt); print('  ORACLE bias-comp: g1 %.2f g2 %.2f pb %s'%(gstat(pn,ph,Yt)[0],gstat(pn[hnd],ph[hnd],Yt[hnd])[0],[int(round((pn[Yt==b]==b).mean()*100)) for b in range(12)]))
    # (c) fc1-undo via true DeltaA,Deltaa but rank-limited: top-r svd of dA
    dA=A2-Ah; da=a2-ah
    for r in [1,2,4,8,12]:
        U_,S_,Vt_=np.linalg.svd(dA,full_matrices=False)
        dAr=(U_[:,:r]*S_[:r])@Vt_[:r]
        A3=A2-dAr
        pn=pred(A3,a2-da,C2,c2,Gt)
        print('  ORACLE fc1 rank%d-undo: g1 %.2f g2 %.2f pb %s'%(r,gstat(pn,ph,Yt)[0],gstat(pn[hnd],ph[hnd],Yt[hnd])[0],[int(round((pn[Yt==b]==b).mean()*100)) for b in range(12)]))
    np.savez('/work/surG2_%d.npz'%seed,Ah=Ah,ah=ah,Ch=Ch,ch=ch,A2=A2,a2=a2,C2=C2,c2=c2,Gt=Gt,Yt=Yt)
print('total %.1f s'%(time.time()-t00))
