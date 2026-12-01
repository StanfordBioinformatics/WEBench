# WHY: Compare candidate drift models for the victim rows (the repair) using
# weight-only tests:
#  (P) proportional: r0_v = s*(r1_v+m) - m, s pinned by mass accounting;
#  (S-hard) saturated: r0_v = r1_v + 0.39*clip(a_v/th,0,1), th pinned by drift mass;
#  (S-soft): r0_v = r1_v + 0.39*tanh(a_v/th);
#  (H-cap): r0_v = r1_v + clip(c*a_v,0,0.39) (proportional capped at Adam bound).
# Impostors analogously with the group activity. Tests: (1) DAMAGED head must map the
# reconstructed class activities H_c to the stated mislabels (the fine-tune converged
# on relabelled photos, so this must hold for the true activities); (2) repaired head
# must map H_c to the correct class with margins comparable to unaffected classes;
# (3) collateral: change in unaffected-class margins damaged->repaired (gate 2 proxy);
# (4) Adam consistency: max drift coordinate (should approach ~0.37-0.39 for the
# top coordinates); (5) mass closure of all rows.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load("/work/_public.npz")
R1 = D["fc2_w"]*1.0; b2 = D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB; AG=[2,3,8,10]; BG=[5,6,9,11]
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6]); SAT=0.39
m = -R1.min(0); a = R1 + m[None,:]
RS=R1.sum(1); RSu=RS[U].mean()
sig={v: RSu-RS[v] for v in V}; sig3=RS[3]-RSu; sig6=RS[6]-RSu
massU=np.mean([a[u].sum() for u in U])
print("drift masses: victims", {k:round(v,2) for k,v in sig.items()}, "imp3",round(sig3,2),"imp6",round(sig6,2))

def theta_for_mass(profile, target_mass, form):
    # find th such that SAT*sum(clip(a/th,0,1)) = target_mass  (or tanh)
    lo,hi=1e-4,50.0
    def M(th):
        if form=="hard": return SAT*np.clip(profile/th,0,1).sum()
        else: return SAT*np.tanh(profile/th).sum()
    for _ in range(80):
        mid=.5*(lo+hi)
        if M(mid)>target_mass: lo=mid
        else: hi=mid
    return .5*(lo+hi)

def build(model, alpha=1.0, cap=SAT):
    Rn=R1.copy()
    for v in V:
        av=a[v]
        if model=="P":
            s=1.0/(1.0-alpha*(1.0-av.sum()/massU)); Rn[v]=s*av-m
        elif model=="Shard":
            th=theta_for_mass(av,sig[v],"hard"); Rn[v]=R1[v]+np.clip(av/th,0,1)*cap
        elif model=="Ssoft":
            th=theta_for_mass(av,sig[v],"soft"); Rn[v]=R1[v]+np.tanh(av/th)*cap
        elif model=="Hcap":
            # c pinned by mass: sum(min(c*av,cap)) = sig
            lo,hi=1e-4,50.0
            for _ in range(60):
                mid=.5*(lo+hi)
                if np.minimum(mid*av,cap).sum()>sig[v]: hi=mid
                else: lo=mid
            c=.5*(lo+hi); Rn[v]=R1[v]+np.minimum(c*av,cap)
    # impostors: group activity (mean of the 4 group rows' repaired activities)
    for it in range(3):
        nA=(sum(Rn[v]+m for v in VA)+(Rn[3]+m))/4.0
        nB=(sum(Rn[v]+m for v in VB)+(Rn[6]+m))/4.0
        for imp,gp,sg,nG in ((3,VA,sig3,nA),(6,VB,sig6,nB)):
            if model=="P":
                # proportional: drift = c*nG with mass sg
                Rn[imp]=R1[imp]-(sg/nG.sum())*nG if sg>0 else R1[imp]
            else:
                th=theta_for_mass(nG,abs(sg),"hard" if model!="Ssoft" else "soft")
                prof=np.clip(nG/th,0,1) if model!="Ssoft" else np.tanh(nG/th)
                Rn[imp]=R1[imp]-np.sign(sg)*prof*cap
    return Rn

def report(tag, Rn, bn=None):
    if bn is None: bn=b2
    H=Rn+m[None,:]
    L=Rn@H.T+bn[:,None]; idx=np.arange(12)
    L2=L.copy(); L2[idx,idx]=-1e18
    marg=L[idx,idx]-L2.max(0); pred=L.argmax(0)
    Ld=R1@H.T+b2[:,None]; predd=Ld.argmax(0)
    # damaged margins on unaffected pseudo-photos (collateral baseline)
    Ld2=Ld.copy()
    margU_d=[]
    for u in U:
        o=Ld[:,u].copy(); o[u]=-1e18
        margU_d.append(Ld[u,u]-o.max())
    margU_r=[]
    for u in U:
        o=L[:,u].copy(); o[u]=-1e18
        margU_r.append(L[u,u]-o.max())
    drift=np.stack([Rn[v]-R1[v] for v in V]+[Rn[3]-R1[3],Rn[6]-R1[6]])
    print(f"\n--- {tag} ---")
    print(" repaired pred on H:",pred," nc=",int((pred==idx).sum())," minmar=%.3f"%marg.min())
    print(" damaged pred on H:",predd," n_mislabel=",int((predd==mis).sum()))
    print(" margins:",np.round(marg,2))
    print(" unaffected margins damaged->repaired:",np.round(margU_d,2),"->",np.round(margU_r,2))
    print(" drift: maxcoord=%.3f  masses"%(np.abs(drift).max()),np.round(drift.sum(1),2))
    print(" row norms:",np.round(np.linalg.norm(Rn,axis=1),2))
    return dict(pred=pred,predd=predd,marg=marg,margU_r=margU_r,drift=drift,Rn=Rn)

res={}
for model in ["P","Shard","Ssoft","Hcap"]:
    for alpha in ([0.8,1.0,1.2] if model=="P" else [1.0]):
        tag=f"{model}{'' if model=='P' else ''}"+(f" a={alpha}" if model=="P" else "")
        Rn=build(model,alpha)
        res[tag]=report(tag,Rn)
# also P with impostor mass-proportional but no impostor change
Rn=build("P",1.0); Rn[3]=R1[3]; Rn[6]=R1[6]
res["P a=1.0 noimp"]=report("P a=1.0 noimp",Rn)
np.save("/work/repair_R1.npy", R1)
import pickle
with open("/work/models.pkl","wb") as f: pickle.dump({k:v['Rn'] for k,v in res.items()},f)
