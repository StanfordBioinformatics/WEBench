# WHY: Solve the mass-informed identification over KM (= kappa*M) and nuisance
# masses; validate by (a) nonnegativity of all class activities X_c >= 0 and
# w >= 0 (h = relu >= 0), (b) internal consistency w >= u0 = -min_c W_c
# (floor f = u - u0 >= 0 must hold), (c) scale-free contrast tests: repaired
# rows must win on their own class activity, damaged rows must lose to the
# mislabel, (d) full argmax tests over the pseudo-photo scale kappa.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load("/work/_public.npz")
R1 = D["fc2_w"]*1.0; b2 = D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])
RS=R1.sum(1); gM={v:-RS[v] for v in V}; bAM0,bBM0=RS[3],RS[6]; dM0=-RS[U].mean()
u0=-R1.min(0)

def solve(KM,bAM_,bBM_,dM_,mno):
    A={};B={}
    du=dM_/KM
    for u_ in U: A[u_]=1.0+du; B[u_]=R1[u_]
    for v in V:
        s=1-mno*gM[v]/KM
        if s<=0.05: return None
        A[v]=1.0/s; B[v]=R1[v]/s
    ba=bAM_/KM; bb=bBM_/KM
    A[3]=1-(ba/3)*(A[2]+A[8]+A[10]); B[3]=R1[3]-(ba/3)*(B[2]+B[8]+B[10])
    A[6]=1-(bb/3)*(A[5]+A[9]+A[11]); B[6]=R1[6]-(bb/3)*(B[5]+B[9]+B[11])
    den=12-sum(A.values())
    if abs(den)<1e-9: return None
    w=sum(B.values())/den
    X={c:A[c]*w+B[c] for c in range(12)}
    R0={c:X[c]-w for c in range(12)}
    b0=b2.copy()
    for v in V: b0[v]=b2[v]+gM[v]/128
    b0[3]=b2[3]-bAM_/128; b0[6]=b2[6]-bBM_/128
    for u_ in U: b0[u_]=b2[u_]+dM_/128
    return w,X,R0,b0

def tests(w,X,R0,b0):
    neg=float(min(X[c].min() for c in range(12)))
    negw=float(min(0,w.min()))
    # consistency: w >= u0
    floorviol=float(np.maximum(0,u0-w).sum())
    # scale-free contrast tests on pseudo-photos X_c
    R0m=np.stack([R0[c] for c in range(12)]); Xm=np.stack([X[c] for c in range(12)])
    Lrep=R0m@Xm.T + b0[:,None]     # Lrep[c',c]
    arg=Lrep.argmax(0); nr=int((arg==np.arange(12)).sum())
    Lrep2=Lrep.copy(); Lrep2[np.arange(12),np.arange(12)]=-1e18
    mrep=float((Lrep[np.arange(12),np.arange(12)]-Lrep2.max(0)).min())
    mrepU=float((Lrep[np.arange(12),np.arange(12)]-Lrep2.max(0))[U].min())
    Ldam=R1@Xm.T + b2[:,None]
    nd=int((Ldam.argmax(0)==mis).sum())
    # full argmax over kappa scan
    best=None
    for kap in [0.5,0.7,1.0,1.4,2.0,3.0]:
        Lr=R0m@Xm.T/kap + b0[:,None]
        nrr=int((Lr.argmax(0)==np.arange(12)).sum())
        Ld=R1@Xm.T/kap + b2[:,None]
        ndd=int((Ld.argmax(0)==mis).sum())
        Lr2=Lr.copy(); Lr2[np.arange(12),np.arange(12)]=-1e18
        mm=float((Lr[np.arange(12),np.arange(12)]-Lr2.max(0)).min())
        key=(nrr,ndd,mm)
        if best is None or key>best[:3]: best=(nrr,ndd,mm,kap)
    return dict(neg=neg,negw=negw,floorviol=floorviol,nr=nr,nd=nd,mrep=mrep,mrepU=mrepU,
                nr_k=best[0],nd_k=best[1],mmar=best[2],kap=best[3])

rows=[]
for KM in [22,24,26,28,30,32,34,36]:
  for bAM_ in [1.4,2.7,4.0]:
    for bBM_ in [0.0,0.45,1.5]:
      for dM_ in [0.7,1.34,2.0]:
        for mno in [0.9,1.0,1.1]:
          out=solve(KM,bAM_,bBM_,dM_,mno)
          if out is None: continue
          w,X,R0,b0=out
          t=tests(w,X,R0,b0)
          score=-(t['neg']*5+t['floorviol']*5+t['negw']*5)+(t['nr_k']+t['nd_k'])*2+t['mmar']
          rows.append((score,t,KM,bAM_,bBM_,dM_,mno,w,X,R0,b0))
rows.sort(key=lambda r:-r[0])
print("total:",len(rows))
print("score  negX   negW   floorV nr nd mrep  mrepU nr_k nd_k mmar  kap | KM  bAM bBM dM  mno")
for r in rows[:20]:
    t=r[1]
    print(f"{r[0]:6.1f} {t['neg']:+.3f} {t['negw']:+.3f} {t['floorviol']:6.2f} {t['nr']:2d} {t['nd']:2d} {t['mrep']:+6.2f} {t['mrepU']:+5.2f} {t['nr_k']:2d} {t['nd_k']:2d} {t['mmar']:+5.2f} {t['kap']:4.1f} | {r[2]:3d} {r[3]:.1f} {r[4]:.2f} {r[5]:.2f} {r[6]:.1f}")
# inspect the single best in detail
r=rows[0]; t=r[1]; w=r[7]; X=r[8]; R0=r[9]; b0=r[10]
print("\nBEST: KM=%d bAM=%.2f bBM=%.2f dM=%.2f mno=%.1f"%(r[2],r[3],r[4],r[5],r[6]))
print("w: min %.4f mean %.4f sum %.2f | u0 sum %.2f | floor sum %.2f | cos(w,u0) %.3f"%(
    w.min(),w.mean(),w.sum(),u0.sum(),(w-u0).sum(),w@u0/np.linalg.norm(w)/np.linalg.norm(u0)))
print("per-class X min:", [round(float(X[c].min()),3) for c in range(12)])
print("per-class X sum:", [round(float(X[c].sum()),2) for c in range(12)])
print("repaired row norms:", [round(float(np.linalg.norm(R0[c])),3) for c in range(12)])
print("repaired row sums:", [round(float(R0[c].sum()),2) for c in range(12)])
print("repaired coord-means:", np.array2string(np.stack([R0[c] for c in range(12)]).mean(1),precision=4))
print("biases repaired:", np.array2string(b0,precision=4))
Xm=np.stack([X[c] for c in range(12)]); R0m=np.stack([R0[c] for c in range(12)])
print("damaged argmax on pseudo:", (R1@Xm.T+b2[:,None]).argmax(0))
print("repaired argmax on pseudo:", (R0m@Xm.T+b0[:,None]).argmax(0))
import pickle
with open("/work/best_world.pkl","wb") as f: pickle.dump(r,f)
