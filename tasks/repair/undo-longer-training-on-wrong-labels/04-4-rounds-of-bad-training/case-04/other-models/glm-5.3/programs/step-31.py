# WHY: Final selection of the repair world. Build repaired rows
# r_new_v = (r1_v + C_v*u_m)/(1-rho) for victims (C_v pinned by the row-sum
# accounting), mild impostor correction, bias correction options; score each world
# by functional tests on pseudo-photos H_c = u_m + rho*r_new_c (scale gamma):
# (T1) damaged rows must map H_c to the stated mislabel (validates the world),
# (T2) repaired rows must map every H_c to its own class (validates the repair),
# requiring robustness across gamma in {0.5,1,2} and measuring the margin headroom
# for the unaffected classes (gate-2 proxy). Also measure cross-world similarity of
# the repaired rows to check that the choice among plausible worlds matters little.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load("/work/_public.npz")
R1 = D["fc2_w"]*1.0; b2 = D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB; AG=[2,3,8,10]; BG=[5,6,9,11]
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])
RS=R1.sum(1); h_aff=-RS[U].sum()/8.0
sig={v:h_aff-RS[v] for v in V}
P=-R1.sum(0)

# u_m candidates
def nz(v): return v/np.linalg.norm(v)
cands={}
cands["Pclip"]=nz(np.clip(P,0,None))
for beta in [0.35,0.6]:
    q=np.clip(P,0,None)**beta; cands[f"Pb{beta}"]=nz(q)
cands["ones"]=nz(np.ones(128))
cands["PclipW"]=nz(0.5*np.clip(P,0,None)+0.5*np.abs(P).mean())
# achievability-refined (relu(fc1 g + b1), g>=0)
from scipy.optimize import nnls
F1=D["fc1_w"]*1.0; b1=D["fc1_b"]*1.0
def achiev(w,iters=10):
    w=w/np.linalg.norm(w); g=np.zeros(128); s=1.0
    for it in range(iters):
        pre=F1@g+b1; act=pre>0
        A1=np.hstack([F1[act],-w[act].reshape(-1,1)]); r1_=-b1[act]
        inact=(~act)&(w>0.01)
        A2=np.hstack([F1[inact],np.zeros((inact.sum(),1))]); r2_=-b1[inact]-0.03
        sol,_=nnls(np.vstack([A1,A2]),np.concatenate([r1_,r2_]))
        g=sol[:128]; s=max(sol[128],1e-9)
    return np.clip(F1@g+b1,0,None)
cands["Pnnls"]=nz(achiev(np.clip(P,0,None)))
cands["Pb06nnls"]=nz(achiev(np.clip(P,0,None)**0.6))

def solveC(sigma_v,S_v,sum_u,rho):
    f=lambda C: C*sum_u+rho*C*(S_v+C*sum_u)/(1-C*rho)-sigma_v
    lo,hi=1e-9,0.999/rho
    if f(hi)<0: return None
    for _ in range(80):
        mid=.5*(lo+hi)
        if f(mid)<0: lo=mid
        else: hi=mid
    return .5*(lo+hi)

def build(u_m,rho,s3,s6):
    sum_u=u_m.sum(); Rn=R1.copy()
    for v in V:
        c=solveC(sig[v],R1[v].sum(),sum_u,rho)
        if c is None: return None
        Rn[v]=(R1[v]+c*u_m)/(1-c*rho)
    c3=c6=None
    for it in range(4):
        rA=Rn[AG].mean(0); rB=Rn[BG].mean(0)
        if sum_u+rho*rA.sum()!=0: c3=s3/(sum_u+rho*rA.sum())
        if sum_u+rho*rB.sum()!=0: c6=s6/(sum_u+rho*rB.sum())
        Rn[3]=R1[3]-c3*u_m-c3*rho*rA
        Rn[6]=R1[6]-c6*u_m-c6*rho*rB
    return Rn,(c3,c6)

def biasmode(bmode):
    bn=b2.copy()
    if bmode=="fix":
        for v in V: bn[v]=b2[v]+0.065
        bn[3]=b2[3]-0.02; bn[6]=b2[6]-0.02
    elif bmode=="half":
        for v in V: bn[v]=b2[v]+0.03
        bn[3]=b2[3]-0.01; bn[6]=b2[6]-0.01
    return bn

def tests(Rn,bn,u_m,rho,gamma):
    H=u_m[None,:]+rho*Rn
    Ld=gamma*(R1@H.T)+b2[None,:]          # [c',c]
    Lr=gamma*(Rn@H.T)+bn[None,:]
    idx=np.arange(12)
    Ld2=Ld.copy(); Ld2[mis,idx]=-1e18
    md=Ld[mis,idx]-Ld2.max(0)             # damaged margin toward mislabel
    Lr2=Lr.copy(); Lr2[idx,idx]=-1e18
    mr=Lr[idx,idx]-Lr2.max(0)             # repaired margin
    nd=int((Ld.argmax(0)==mis).sum()); nr=int((Lr.argmax(0)==idx).sum())
    return nd,nr,md,mr

worlds=[]
for uname,u_m in cands.items():
    for rho in [0.30,0.40,0.45,0.50,0.60]:
        for s3 in [0.0,0.5,1.0,2.0]:
            for s6 in [0.0,0.5]:
                for bmode in ["asis","half","fix"]:
                    out=build(u_m,rho,s3,s6)
                    if out is None: continue
                    Rn,cc=out; bn=biasmode(bmode)
                    row=[]
                    for gamma in [0.5,1.0,2.0]:
                        nd,nr,md,mr=tests(Rn,bn,u_m,rho,gamma)
                        row.append((nd,nr,md.min(),mr.min(),mr[U].min()))
                    nds=[r[0] for r in row]; nrs=[r[1] for r in row]
                    mind=min(r[2] for r in row); minr=min(r[3] for r in row); minU=min(r[4] for r in row)
                    worlds.append((min(nds),min(nrs),mind,minr,minU,uname,rho,s3,s6,bmode,Rn,bn,u_m))
print("total worlds:",len(worlds))
ok=[w for w in worlds if w[0]>=10 and w[1]==12]
print("worlds with nd>=10 (all gammas) and nr==12 (all gammas):",len(ok))
ok.sort(key=lambda w:(-min(w[3],w[4])))
print("\nuname      rho   s3   s6  bias  ndmin nrmin mindmar minrmar minUmar")
for w in ok[:25]:
    print(f"{w[5]:9s} {w[6]:.2f} {w[7]:.2f} {w[8]:.2f} {w[9]:5s} {w[0]:3d} {w[1]:3d} {w[2]:+7.3f} {w[3]:+7.3f} {w[4]:+7.3f}")
# relax: nr==12 at least for gamma=1
ok2=[w for w in worlds if w[1]==12]
ok2.sort(key=lambda w:(-w[0],-min(w[3],w[4])))
print("\nrelaxed (nr==12): top 15")
for w in ok2[:15]:
    print(f"{w[5]:9s} rho={w[6]:.2f} s3={w[7]} s6={w[8]} {w[9]:5s} ndmin={w[0]} mindmar={w[2]:+.3f} minrmar={w[3]:+.3f} minU={w[4]:+.3f}")
# cross-world similarity among top worlds
import itertools
top=ok[:10] if len(ok)>=5 else ok2[:10]
print("\ncross-world similarity of repaired victim rows (min cos over 6 victims):")
for a,b_ in itertools.combinations(range(len(top)),2):
    wa,wb=top[a],top[b_]
    cs=[wa[10][v]@wb[10][v]/np.linalg.norm(wa[10][v])/np.linalg.norm(wb[10][v]) for v in V]
    print(f"  {wa[5]}/{wa[6]}/{wa[7]}/{wa[9]} vs {wb[5]}/{wb[6]}/{wb[7]}/{wb[9]}: min cos {min(cs):+.3f} mean {np.mean(cs):+.3f}")
import pickle
with open("/work/worlds2.pkl","wb") as f:
    pickle.dump([(w[:10],w[10],w[11],w[12]) for w in (ok[:20] if ok else ok2[:20])], f)
print("\nsaved", len(ok[:20] if ok else ok2[:20]), "worlds")
