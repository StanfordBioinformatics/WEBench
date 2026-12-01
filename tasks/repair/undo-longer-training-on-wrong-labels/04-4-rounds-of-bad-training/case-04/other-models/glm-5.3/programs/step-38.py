# WHY: Final design scan. Repair: r0_v = s_v*(r1_v+m) - m with s_v = 1/(1-alpha*rho_v),
# rho_v from mass accounting (victim activity deficit); impostors r0_3 = r1_3 - beta*c3*nu_A;
# biases b0_v = b_v + sig_v/128 (matches the measured aggregate victim bias deficit -0.049
# vs estimate 0.047), b0_3 = b_3 - beta*sig3/128. Metrics: pseudo-photo margins for all
# classes (noise floor ~0.15 from healthy class 1), segment-flip robustness (how far
# toward any rival class the pseudo-photo can move before the argmax flips), and the
# Adam bound. Choose (alpha, beta) maximizing worst-case robustness, then write the
# submission file (U2 V2 = [R0-R1 | b0-b2], U1 V1 = 0).
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load("/work/_public.npz")
R1 = D["fc2_w"]*1.0; b2 = D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])
m = -R1.min(0); a = R1 + m[None,:]
RS=R1.sum(1); RSu=RS[U].mean()
sig={v: RSu-RS[v] for v in V}; sig3=RS[3]-RSu; sig6=RS[6]-RSu
massU=np.mean([a[u].sum() for u in U])
rho0={v: 1.0-a[v].sum()/massU for v in V}
print("rho0:", {k:round(v,3) for k,v in rho0.items()})

def build(alpha, beta):
    Rn=R1.copy(); bn=b2.copy()
    for v in V:
        s=1.0/(1.0-alpha*rho0[v])
        Rn[v]=s*a[v]-m
        bn[v]=b2[v]+alpha*sig[v]/128.0
    for it in range(4):
        nuA=(sum(Rn[v]+m for v in VA)+(Rn[3]+m))/4.0
        nuB=(sum(Rn[v]+m for v in VB)+(Rn[6]+m))/4.0
        c3=beta*sig3/nuA.sum(); c6=beta*sig6/nuB.sum()
        Rn[3]=R1[3]-c3*nuA; Rn[6]=R1[6]-c6*nuB
    bn[3]=b2[3]-beta*sig3/128.0; bn[6]=b2[6]-beta*sig6/128.0
    return Rn,bn

def evalrep(alpha,beta,verbose=False):
    Rn,bn=build(alpha,beta)
    H=Rn+m[None,:]
    L=Rn@H.T+bn[:,None]; idx=np.arange(12)
    L2=L.copy(); L2[idx,idx]=-1e18
    marg=L[idx,idx]-L2.max(0); pred=L.argmax(0)
    # flip robustness
    minflip=np.ones(12)
    for c in range(12):
        for j in range(12):
            if j==c: continue
            lo,hi=0.0,1.0
            if L[j,c]<=L[c,c]: continue
            for _ in range(25):
                t=.5*(lo+hi); h=(1-t)*H[c]+t*H[j]
                z=Rn@h+bn
                if z.argmax()==c: lo=t
                else: hi=t
            minflip[c]=min(minflip[c],lo)
    if verbose:
        print("  pred:",pred," margins:",np.round(marg,3))
        print("  minflip per class:",np.round(minflip,3))
    return dict(pred=pred,marg=marg,minflip=minflip,
                nc=int((pred==idx).sum()),
                vmar=float(marg[V].min()), imar=float(marg[[3,6]].min()),
                umar=float(marg[U].min()),
                vflip=float(minflip[V].min()), iflip=float(minflip[[3,6]].min()),
                uflip=float(minflip[U].min()))

print("\nscan (alpha, beta):")
print("a    b   | nc vmar  imar  umar | vflip iflip uflip")
best=None
for alpha in [0.85,0.95,1.0,1.05,1.15]:
    for beta in [0.0,0.3,0.5,0.7,0.85,1.0]:
        e=evalrep(alpha,beta)
        # robustness score: worst flip among all classes, with victims weighted 6:2
        worst=min(e['vflip'], e['iflip'], e['uflip'])
        print(f"{alpha:.2f} {beta:.2f} | {e['nc']:2d} {e['vmar']:+.2f} {e['imar']:+.2f} {e['umar']:+.2f} | {e['vflip']:.3f} {e['iflip']:.3f} {e['uflip']:.3f}")
        key=(worst, e['vmar']+e['imar'])
        if best is None or key>best[0]: best=(key,alpha,beta,e)
print("\nBEST:", "alpha=%.2f beta=%.2f"%(best[1],best[2]))
evalrep(best[1],best[2],verbose=True)
alpha,beta=best[1],best[2]
Rn,bn=build(alpha,beta)
dW=Rn-R1; db=bn-b2
print("\ndW row norms:",np.round(np.linalg.norm(dW,axis=1),3)," db:",np.round(db,4))
print("max |dW| = %.3f (Adam bound 0.392)"%np.abs(dW).max())
np.savez("/work/delta.npz", dW=dW, db=db, alpha=alpha, beta=beta)
