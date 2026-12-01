# WHY: Refine the identification: finer grid around the best worlds, plus a
# robustness metric computable from weights alone: for each class c and distractor
# j, walk along the segment from pseudo-photo c toward pseudo-photo j and find
# where the argmax flips (t*=1 means the whole half-segment stays correct). The
# distribution of flip distances for the 4 unaffected classes (whose rows are the
# healthy ones) is the reference; a good repair makes victim classes match it.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load("/work/_public.npz")
R1 = D["fc2_w"]*1.0; b2 = D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB; AG=[2,3,8,10]; BG=[5,6,9,11]
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])
RS=R1.sum(1); h_aff=-RS[U].sum()/8.0
sig={v:h_aff-RS[v] for v in V}; sig3,sig6=RS[3]-h_aff, RS[6]-h_aff
sigA=np.mean([sig[v] for v in VA]); sigB=np.mean([sig[v] for v in VB])
P=-R1.sum(0)
def achiev(w,iters=10):
    from scipy.optimize import nnls
    F1=D["fc1_w"]*1.0; b1=D["fc1_b"]*1.0
    w=w/np.linalg.norm(w); g=np.zeros(128); s=1.0
    for it in range(iters):
        pre=F1@g+b1; act=pre>0
        A1=np.hstack([F1[act],-w[act].reshape(-1,1)]); r1_=-b1[act]
        inact=(~act)&(w>0.01)
        A2=np.hstack([F1[inact],np.zeros((inact.sum(),1))]); r2_=-b1[inact]-0.03
        sol,_=nnls(np.vstack([A1,A2]),np.concatenate([r1_,r2_]))
        g=sol[:128]; s=max(sol[128],1e-9)
    return np.clip(F1@g+b1,0,None)
cands={"Pclip":np.clip(P,0,None),"Praw":P.copy(),
       "mix":np.clip(0.75*P+0.25*(-R1[U].mean(0)),0,None),
       "ones":np.ones(128),"Pnnls":achiev(np.clip(P,0,None)),
       "mixnnls":achiev(np.clip(0.75*P+0.25*(-R1[U].mean(0)),0,None))}
for k in cands: cands[k]=cands[k]/np.linalg.norm(cands[k])

def solveC(sigma_v,S_v,sum_u,rho):
    f=lambda C: C*sum_u+rho*C*(S_v+C*sum_u)/(1-C*rho)-sigma_v
    lo,hi=1e-9,0.999/rho
    if f(hi)<0: return None
    for _ in range(80):
        mid=.5*(lo+hi)
        if f(mid)<0: lo=mid
        else: hi=mid
    return .5*(lo+hi)

def build(u_m,rho,s3,s6,sigmode,biasmode):
    sum_u=u_m.sum(); Rn=R1.copy(); bn=b2.copy()
    sv=dict(sig)
    if sigmode=="group":
        for v in VA: sv[v]=sigA
        for v in VB: sv[v]=sigB
    for v in V:
        c=solveC(sv[v],R1[v].sum(),sum_u,rho)
        if c is None: return None
        Rn[v]=(R1[v]+c*u_m)/(1-c*rho)
    for it in range(4):
        rA=Rn[AG].mean(0); rB=Rn[BG].mean(0)
        c3=s3/(sum_u+rho*rA.sum()); c6=s6/(sum_u+rho*rB.sum())
        Rn[3]=R1[3]-c3*u_m-c3*rho*rA; Rn[6]=R1[6]-c6*u_m-c6*rho*rB
    if biasmode=="fix":
        for v in V: bn[v]=b2[v]+0.065
        bn[3]=b2[3]-0.02; bn[6]=b2[6]-0.02
    elif biasmode=="eq0":
        bn=np.zeros(12)
    return Rn,bn,c3,c6

def flipdist(Rn,bn,u_m,rho,gamma):
    H=u_m[None,:]+rho*Rn
    L=gamma*(Rn@H.T)+bn[None,:]
    tmin=1.0
    for c in range(12):
        for j in range(12):
            if j==c: continue
            # walk h(t) = (1-t) H_c + t H_j ; find flip
            lo,hi=0.0,1.0
            if L[j,c]<=L[c,c]: continue
            # binary search flip point
            for _ in range(40):
                mid=.5*(lo+hi); hm=(1-mid)*H[c]+mid*H[j]
                z=gamma*(Rn@hm)+bn
                if z.argmax()==c: lo=mid
                else: hi=mid
            tmin=min(tmin,lo)
    return tmin

results=[]
for uname,u_m in cands.items():
    for rho in [0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.7]:
        for s3 in [0.5,1.0,1.5,2.0,3.0]:
            for s6 in [0.0,0.5,1.0,2.0]:
                for sigmode in ["per","group"]:
                    for biasmode in ["asis","fix"]:
                        out=build(u_m,rho,s3,s6,sigmode,biasmode)
                        if out is None: continue
                        Rn,bn,c3,c6=out
                        for gamma in [0.5,1.0]:
                            H=u_m[None,:]+rho*Rn
                            Ld=gamma*(R1@H.T)+b2[None,:]
                            nd=int((Ld.argmax(0)==mis).sum())
                            Lr=gamma*(Rn@H.T)+bn[None,:]
                            nr=int((Lr.argmax(0)==np.arange(12)).sum())
                            Lr2=Lr.copy(); Lr2[np.arange(12),np.arange(12)]=-1e18
                            minmar=float((Lr[np.arange(12),np.arange(12)]-Lr2.max(0)).min())
                            results.append((nd,nr,minmar,uname,rho,s3,s6,sigmode,biasmode,gamma,Rn,bn))
print("total:",len(results))
results.sort(key=lambda t:(-(t[0]+t[1]), -min(t[2],0)))
print("\ntop by (nd+nr, margin):")
seen=set()
for t in results:
    key=(t[3],t[4],t[5],t[6],t[7],t[8],t[9])
    if key in seen: continue
    seen.add(key)
    if len(seen)>18: break
    print(f"nd={t[0]:2d} nr={t[1]:2d} minmar={t[2]:+.3f} | {t[3]:8s} rho={t[4]:.2f} s3={t[5]} s6={t[6]} {t[7]} {t[8]} g={t[9]}")
# flip-distance for the best few worlds + reference for unaffected classes
print("\nflip distances (min over distractors) for top worlds:")
cnt=0
for t in results:
    if t[0]+t[1]<21: continue
    u_m=cands[t[3]]; Rn=t[10]; bn=t[11]
    td=flipdist(Rn,bn,u_m,t[4],t[9])
    # reference: build a "healthy-only" head from unaffected rows to compare? use same Rn
    print(f"nd={t[0]} nr={t[1]} {t[3]} rho={t[4]} {t[7]} {t[8]} g={t[9]}: min flip t*={td:.3f}")
    cnt+=1
    if cnt>=8: break
import pickle
with open("/work/top_worlds.pkl","wb") as f:
    pickle.dump([(t[:10],t[10],t[11]) for t in results[:200]], f)
