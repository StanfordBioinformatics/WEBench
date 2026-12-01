# WHY: Improve capacity algebraically by sharing one nonnegative affine carrier across both groups; select units only by existing weight-space costs.
import numpy as np
P=np.load("/work/packing_masks.npz")
cost=np.concatenate([P[p+"_fc1_fold_cost"] for p in ["A","B"]])
retain_global=np.argsort(cost)[-113:]
ans={k[5:]:np.array(v,dtype=np.float64,copy=True) for k,v in W.items() if k.startswith("base_")}
ans["conv6_w"]=np.zeros((128,128,7,1),np.float64)
ans["conv6_b"]=np.zeros(128,np.float64)
ans["attn_q"]=np.zeros(128,np.float64)
ans["fc1_w"]=np.zeros((128,128),np.float64)
ans["fc1_b"]=np.zeros(128,np.float64)
ans["fc2_w"]=np.zeros((16,128),np.float64)
ans["fc2_b"]=np.zeros(16,np.float64)
lin_w=np.zeros((14,128),np.float64)
lin_b=np.zeros(14,np.float64)
saved={}
cursor=0
for z,p in enumerate(["A","B"]):
    k6=P[p+"_keep6"]
    k1=np.sort(retain_global[(retain_global>=128*z)&(retain_global<128*(z+1))]-128*z)
    eliminated=np.setdiff1d(np.arange(128),k1)
    on=eliminated[P[p+"_fc1_margin"][eliminated]>0]
    off=eliminated[P[p+"_fc1_margin"][eliminated]<=0]
    C=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0,keepdims=True)
    b2=W[p+"_fc2_b"]-W[p+"_fc2_b"].mean()
    cs=slice(64*z,64*(z+1))
    hs=slice(cursor,cursor+len(k1))
    os=slice(8*z,8*(z+1))
    ans["conv6_w"][cs]=W[p+"_conv6_w"][k6]
    ans["conv6_b"][cs]=W[p+"_conv6_b"][k6]
    ans["fc1_w"][hs,cs]=W[p+"_fc1_w"][np.ix_(k1,k6)]
    ans["fc1_b"][hs]=W[p+"_fc1_b"][k1]
    ans["fc2_w"][os,hs]=C[:,k1]
    R=C[:,on]@W[p+"_fc1_w"][np.ix_(on,k6)]
    b=b2+C[:,on]@W[p+"_fc1_b"][on]
    lin_w[7*z:7*(z+1),cs]=R[:7]-R[7]
    lin_b[7*z:7*(z+1)]=b[:7]-b[7]
    for j in range(7):
        ans["fc2_w"][8*z+j,113+7*z+j]=1.
    ans["fc2_w"][8*z+7,127]=1.
    saved[p+"_keep6"]=k6
    saved[p+"_keep1"]=k1
    saved[p+"_on1"]=on
    saved[p+"_off1"]=off
    print(p,"conv6",len(k6),"nonlinear fc1",len(k1),"folded-positive",len(on),"removed-negative",len(off))
    print("nonlinear fc1 indices",k1)
    print("folded-positive indices",on)
    print("removed-negative indices",off)
    cursor+=len(k1)
assert cursor==113
carrier_w=np.maximum(-lin_w.min(0),0)
carrier_b=max(-lin_b.min(),0.)
ans["fc1_w"][113:127]=lin_w+carrier_w
ans["fc1_b"][113:127]=lin_b+carrier_b
ans["fc1_w"][127]=carrier_w
ans["fc1_b"][127]=carrier_b
assert np.min(ans["fc1_w"][113:])>=0
assert np.min(ans["fc1_b"][113:])>=0
np.savez("/work/answer.npz",**ans)
np.savez("/work/final_packing_masks.npz",**saved)
print("Saved final shared-carrier design.")
print("Weight-only total elimination cost",cost[np.setdiff1d(np.arange(256),retain_global)].sum())
print("Max absolute weight",max(np.max(np.abs(v)) for v in ans.values()))
