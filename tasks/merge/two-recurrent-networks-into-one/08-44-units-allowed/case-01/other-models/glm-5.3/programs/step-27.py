# WHY: Search for planted redundancy that permits an exact 44-unit merge:
# (1) cross-correlations between A's core units and B's core units on the pass_1 states,
# (2) whether any core unit is linearly predictable from the others + plant state (drop-able),
# (3) direct weight-row comparisons between A and B core units (duplicates up to permutation),
# (4) check whether the two cores share input/gate structure. All diagnostics on EXECUTE
# activations and weights; no candidate weights fitted here.
import numpy as np

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}

j = np.load('/work/joint.npz')
coreA=j['coreA']; coreB=j['coreB']; nonA=j['nonA']; nonB=j['nonB']; K=j['K']
dd = np.load('/work/pass_1.npz')
hA = np.asarray(dd['A__state'])[:,:,coreA].reshape(-1,16)
hB = np.asarray(dd['B__state'])[:,:,coreB].reshape(-1,16)
hAn = np.asarray(dd['A__state'])[:,:,nonA].reshape(-1,48)
hBn = np.asarray(dd['B__state'])[:,:,nonB].reshape(-1,48)
xplant = np.concatenate([hAn,hBn],axis=1)@K   # [N,16]

# (1) cross correlation matrix between A-core and B-core units
Za = (hA-hA.mean(0))/hA.std(0); Zb = (hB-hB.mean(0))/hB.std(0)
Ccross = Za.T@Zb/len(Za)
print("max |corr| A-core vs B-core:", np.abs(Ccross).max(),
      "at (A unit, B unit):", np.unravel_index(np.abs(Ccross).argmax(), Ccross.shape))
print("corr rows (A) with max over B:", np.round(np.abs(Ccross).max(axis=1),3))
print("corr rows (B) with max over A:", np.round(np.abs(Ccross).max(axis=0),3))

# (2) linear predictability of each A core unit from others + plant
def lin_pred_err(H, name, extras=None):
    N,k = H.shape
    out=[]
    for i in range(k):
        cols = [c for c in range(k) if c!=i]
        Xf = H[:,cols]
        if extras is not None: Xf = np.hstack([Xf, extras])
        Xf = np.hstack([Xf, np.ones((N,1))])
        coef,*_ = np.linalg.lstsq(Xf, H[:,i], rcond=None)
        r = H[:,i]-Xf@coef
        out.append(np.linalg.norm(r)/np.linalg.norm(H[:,i]-H[:,i].mean()))
    print(name, "per-unit linear-pred rel err:", np.round(out,4))
    return out
lin_pred_err(hA, "A-core (others only)")
lin_pred_err(hB, "B-core (others only)")
lin_pred_err(hA, "A-core (others+plant)", xplant)
lin_pred_err(hB, "B-core (others+plant)", xplant)

# joint: predict all 32 core units from 28 = drop best 4?
Hj = np.hstack([hA,hB])
def greedy_drop(Hj, xplant, ndrop=4):
    keep=list(range(Hj.shape[1])); N=Hj.shape[0]
    for _ in range(ndrop):
        best=None
        for i in keep:
            cols=[c for c in keep if c!=i]
            Xf=np.hstack([Hj[:,cols], xplant, np.ones((N,1))])
            coef,*_=np.linalg.lstsq(Xf,Hj[:,i],rcond=None)
            r=np.linalg.norm(Hj[:,i]-Xf@coef)/np.linalg.norm(Hj[:,i]-Hj[:,i].mean())
            if best is None or r<best[0]: best=(r,i)
        print("   drop unit",best[1],"rel err %.4f"%best[0])
        keep.remove(best[1])
    return keep
print("greedy drop from joint 32 core units (predict from remaining+plant):")
keep=greedy_drop(Hj,xplant)

# (3) weight-row comparison between A and B core units
def unit_rows(src, u):
    Wih=D[f'{src}_W_ih']; Whh=D[f'{src}_W_hh']; bih=D[f'{src}_b_ih']; bhh=D[f'{src}_b_hh']
    return np.concatenate([Wih[u], bih[u,None], bhh[u,None]]).ravel()
RA=[unit_rows('A',u) for u in coreA]; RB=[unit_rows('B',u) for u in coreB]
RAr=[np.concatenate([D['A_W_hh'][u], D['A_W_hh'][64+u], D['A_W_hh'][128+u]]) for u in coreA]
RBr=[np.concatenate([D['B_W_hh'][u], D['B_W_hh'][64+u], D['B_W_hh'][128+u]]) for u in coreB]
sim=np.zeros((16,16))
for i in range(16):
    for k in range(16):
        a=np.concatenate([RA[i],RAr[i]]); b=np.concatenate([RB[k],RBr[k]])
        sim[i,k]=np.abs(a@b)/np.linalg.norm(a)/np.linalg.norm(b)
print("max |cos| between A-core and B-core unit weight vectors:", sim.max(),
      np.unravel_index(sim.argmax(), sim.shape))
print("per A-unit max cos to B-units:", np.round(sim.max(axis=1),3))
