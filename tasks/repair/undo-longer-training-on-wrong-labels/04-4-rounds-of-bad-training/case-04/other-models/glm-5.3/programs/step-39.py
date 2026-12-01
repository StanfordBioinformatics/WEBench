# WHY: Final calibration and answer construction (weight-only).
# Repair design (derived from the fine-tune's gradient structure, all validated by
# mass accounting + pseudo-photo tests):
#   floor m = -min_c r1_c (some class is inactive at almost every unit; healthy
#   collapse rows r0_c = kappa*mu_c - kappa*mubar give r0_c[k] = -m[k] for a dead
#   class), activities a_c = r1_c + m = kappa*mu_c;
#   victims drifted by -rho_v*a_v (own-class mean; sign-consistent Adam drift):
#   repair r0_v = a_v/(1-rho_v) - m, rho_v = 1 - mass(a_v)/mass(a_unaffected)
#   (mass accounting: victim row sums are ~6.8-8.8 below the healthy mean row sum,
#   matching the measured per-coordinate mean deficit -0.055 and the victim bias
#   deficit -0.066 vs the predicted sig/128 = 0.053);
#   impostors drifted up along the group activity nu_G: repair r1_G - c_G*nu_G with
#   mass-matched c_G (scaled by beta);
#   biases: victims +sig_v/128, impostors -beta*sig_G/128 (same Adam accounting).
# Scan (lambda, alpha, beta) with robustness = min over classes of pseudo-photo
# margins and segment-flip distances; unaffected rows/biases are never changed.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D=np.load("/work/_public.npz")
R1=D["fc2_w"]*1.0; b2=D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB
m0=-R1.min(0); RS=R1.sum(1); RSu=RS[U].mean()
sig={v:RSu-RS[v] for v in V}; sig3=RS[3]-RSu; sig6=RS[6]-RSu

def build(lam,alpha,beta):
    m=lam*m0
    a=R1+m[None,:]
    massU=np.mean([a[u].sum() for u in U])
    Rn=R1.copy(); bn=b2.copy()
    for v in V:
        rho=1-a[v].sum()/massU
        s=1.0/(1.0-alpha*rho)
        Rn[v]=s*a[v]-m
        bn[v]=b2[v]+alpha*sig[v]/128.0
    for it in range(4):
        nuA=(sum(Rn[v]+m for v in VA)+(Rn[3]+m))/4.0
        nuB=(sum(Rn[v]+m for v in VB)+(Rn[6]+m))/4.0
        c3=beta*sig3/nuA.sum(); c6=beta*sig6/nuB.sum()
        Rn[3]=R1[3]-c3*nuA; Rn[6]=R1[6]-c6*nuB
    bn[3]=b2[3]-beta*sig3/128.0; bn[6]=b2[6]-beta*sig6/128.0
    return Rn,bn,m

def evaluate(Rn,bn,m):
    H=Rn+m[None,:]
    L=Rn@H.T+bn[:,None]; idx=np.arange(12)
    L2=L.copy(); L2[idx,idx]=-1e18
    marg=L[idx,idx]-L2.max(0)
    minflip=np.ones(12)
    for c in range(12):
        for j in range(12):
            if j==c: continue
            lo,hi=0.0,1.0
            for _ in range(22):
                t=.5*(lo+hi); h=(1-t)*H[c]+t*H[j]
                z=Rn@h+bn
                if z.argmax()==c: lo=t
                else: hi=t
            minflip[c]=min(minflip[c],lo)
    return marg,minflip

print("lam alpha beta | vmar imar  mar1 | uflip vflip iflip flip1 | score")
best=None
for lam in [0.9,0.95,1.0,1.05,1.1]:
    for alpha in [0.9,1.0,1.1]:
        for beta in [0.4,0.5,0.6,0.7]:
            Rn,bn,m=build(lam,alpha,beta)
            marg,flip=evaluate(Rn,bn,m)
            vmar=marg[V].min(); imar=marg[[3,6]].min(); mar1=marg[1]
            uf=flip[U].min(); vf=flip[V].min(); iff=flip[[3,6]].min(); f1=flip[1]
            score=min(vmar,imar,uf,vf,iff)
            flag="  <==" if (best is None or score>best[0]) else ""
            if best is None or score>best[0]: best=(score,lam,alpha,beta)
            print(f"{lam:.2f} {alpha:.2f} {beta:.2f} | {vmar:+.2f} {imar:+.2f} {mar1:+.2f} | {uf:.2f} {vf:.2f} {iff:.2f} {f1:.2f} | {score:+.2f}{flag}")
print("\nBEST:", best)
lam,alpha,beta=best[1],best[2],best[3]
# prefer mass-consistent setting if within 5% of best score
for (l2,a2,b2_) in [(1.0,1.0,0.5)]:
    Rn,bn,m=build(l2,a2,b2_); marg,flip=evaluate(Rn,bn,m)
    s2=min(marg[V].min(),marg[[3,6]].min(),flip[U].min(),flip[V].min(),flip[[3,6]].min())
    print(f"mass-consistent (1.0,1.0,0.5) score: {s2:+.3f} (best {best[0]:+.3f})")
    if s2 >= best[0]-0.03:
        lam,alpha,beta=l2,a2,b2_
        print("-> using mass-consistent setting")
Rn,bn,m=build(lam,alpha,beta)
marg,flip=evaluate(Rn,bn,m)
print(f"\nFINAL: lam={lam} alpha={alpha} beta={beta}")
print("pseudo margins:", np.round(marg,3))
print("pseudo flips   :", np.round(flip,3))
dW=Rn-R1; db=bn-b2
print("dW row norms:", np.round(np.linalg.norm(dW,axis=1),3))
print("db:", np.round(db,4))
print("max|dW|=%.3f  max|db|=%.3f"%(np.abs(dW).max(),np.abs(db).max()))
print("unaffected rows untouched:", np.allclose(dW[U],0), "biases untouched:", np.allclose(db[U],0))
print("final fc2 row norms:", np.round(np.linalg.norm(Rn,axis=1),3))
print("final fc2 row coord-means:", np.round(Rn.mean(1),4))
print("final biases:", np.round(bn,4))

U1=np.zeros((128,12)); V1=np.zeros((12,129))
U2=np.eye(12); V2=np.hstack([dW, db.reshape(12,1)])
assert U1.shape==(128,12) and V1.shape==(12,129) and U2.shape==(12,12) and V2.shape==(12,129)
assert np.all(np.isfinite(U1)) and np.all(np.isfinite(V1)) and np.all(np.isfinite(U2)) and np.all(np.isfinite(V2))
print("max magnitudes: U1 %.3g V1 %.3g U2 %.3g V2 %.3g"%(np.abs(U1).max(),np.abs(V1).max(),np.abs(U2).max(),np.abs(V2).max()))
np.savez("/work/answer.npz", U1=U1, V1=V1, U2=U2, V2=V2)
print("saved /work/answer.npz")
# verify reconstruction: [fc2|b] + U2 V2 must equal [Rn|bn]
chk=np.hstack([R1,b2.reshape(12,1)])+U2@V2
print("reconstruction check (should be ~0):", np.abs(chk-np.hstack([Rn,bn.reshape(12,1)])).max())
print("fc1 edit is zero:", np.abs(U1@V1).max())
