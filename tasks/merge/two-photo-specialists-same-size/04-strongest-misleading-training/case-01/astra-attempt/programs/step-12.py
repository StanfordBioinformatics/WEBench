# WHY: Define a fixed weight-only compression rule and inspect its dimensional and algebraic approximation costs.
import numpy as np
from scipy.linalg import helmert
np.set_printoptions(precision=5,suppress=True,linewidth=180)
cl=np.load("/work/weight_clusters.npz")
ph=np.load("/work/phase_indicators.npz")
sets={}
for p in ["A","B"]:
    x=W[p+"_conv6_w"].reshape(128,-1)
    d=x-W["base_conv6_w"].reshape(128,-1)
    u,s,v=np.linalg.svd(d,full_matrices=False)
    coef=u[:,0]*s[0]*np.sign(v[0].sum())
    pf=np.mean(d>0,axis=1)
    lin=np.where(((coef < -0.75)&(np.linalg.norm(d,axis=1)>1.0)) | (pf>0.70))[0]
    dead=np.where((pf<0.025)&((W[p+"_conv6_b"]-W["base_conv6_b"])<0))[0]
    dead=np.setdiff1d(dead,lin)
    non=np.setdiff1d(np.arange(128),np.union1d(lin,dead))
    sets[p+"_L6"]=lin;sets[p+"_D6"]=dead;sets[p+"_N6"]=non
    print(p,"conv6 L",len(lin),lin,"D",len(dead),dead,"N",len(non))
    print(p,"smallest positive-delta fractions",sorted([(round(pf[i],4),i) for i in range(128)])[:24])
    fc=W[p+"_fc2_w"];fc=fc-fc.mean(0)
    ratio=ph[p+"_fc1_ratio"]
    d1=np.where((ratio < -1.5)&(np.linalg.norm(fc,axis=0)<0.2))[0]
    delta=W[p+"_fc1_w"]-W["base_fc1_w"]
    dn=np.linalg.norm(delta,axis=1)
    z=delta/dn[:,None]
    lab=cl[p+"_fc1_k3"]
    coh=[np.linalg.norm(z[lab==j].mean(0)) for j in range(3)]
    l1=np.where((lab==np.argmax(coh))&(ratio>1.5))[0]
    l1=np.setdiff1d(l1,d1)
    sets[p+"_D1"]=d1;sets[p+"_L1"]=l1
    print(p,"fc1 initial L",len(l1),"D",len(d1),d1)
# Extend positive-phase folding only as much as the fixed width requires, ordered by weight coupling.
need=256-sum(len(sets[p+"_D1"])+len(sets[p+"_L1"]) for p in ["A","B"])-113
eligible=sorted([(float(ph[p+"_fc1_ratio"][i]),p,i)
                 for p in ["A","B"] for i in range(128)
                 if i not in sets[p+"_D1"] and i not in sets[p+"_L1"]],reverse=True)
extra=eligible[:max(0,need)]
print("extra affine fc1 units selected by weights",extra)
for _,p,i in extra:
    sets[p+"_L1"]=np.sort(np.r_[sets[p+"_L1"],i])
for p in ["A","B"]:
    sets[p+"_N1"]=np.setdiff1d(np.arange(128),np.union1d(sets[p+"_D1"],sets[p+"_L1"]))
    print(p,"final fc1 N,L,D",*[len(sets[p+"_"+a]) for a in ["N1","L1","D1"]])
union=np.union1d(sets["A_N6"],sets["B_N6"])
rank=127-len(union)
print("merged nonlinear conv6 channels",len(union),"available affine rank",rank)
# Form the folded affine operators for weight-only SVD diagnostics.
Q=helmert(8,full=False).T
Ts=[]; rowweights=[]; Us=[]; bs=[]
for p in ["A","B"]:
    n1,l1=sets[p+"_N1"],sets[p+"_L1"]
    fc=W[p+"_fc2_w"];fc=fc-fc.mean(0)
    U=np.vstack([W[p+"_fc1_w"][n1],Q.T@fc[:,l1]@W[p+"_fc1_w"][l1]])
    b=np.r_[W[p+"_fc1_b"][n1],Q.T@(fc[:,l1]@W[p+"_fc1_b"][l1]+W[p+"_fc2_b"])]
    l6=sets[p+"_L6"]
    T=U[:,l6]@W[p+"_conv6_w"][l6].reshape(len(l6),-1)
    Ts.append(T);Us.append(U);bs.append(b)
    rowweights.append(np.r_[np.maximum(np.linalg.norm(fc[:,n1],axis=0),0.05),np.ones(7)])
T=np.vstack(Ts);rw=np.concatenate(rowweights)
sv=np.linalg.svd(T*rw[:,None],compute_uv=False)
print("weighted folded affine singular values",sv[:70])
for k in sorted(set([16,24,32,40,48,rank])):
    if k>0:
        print("rank",k,"relative Frobenius residual",np.linalg.norm(sv[k:])/np.linalg.norm(sv))
np.savez("/work/design_sets.npz",**sets,union=union,rank=np.array(rank))
