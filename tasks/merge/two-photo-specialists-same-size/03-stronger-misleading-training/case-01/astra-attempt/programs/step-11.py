# WHY: Measure weight-only rank budgets and singular-value tails for the proposed folded linear paths.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
d=np.load("/work/decomp.npz")
masks={}
P=[]
# T maps seven vertical kernel taps to coefficients on the eight input rows after averaging output rows.
T=np.zeros((7,8))
for k in range(7):
    for y in range(8):
        out_y=y-(k-3)
        if 0<=out_y<8:
            T[k,y]=1/8
for p in ["A","B"]:
    dv=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    c=d[p+"_conv6_coeff"]
    ratio=np.linalg.norm(np.maximum(dv,0),axis=1)/(np.linalg.norm(np.minimum(dv,0),axis=1)+1e-20)
    down=np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=0)
    cl=np.flatnonzero((c[:,0]<-.5)&(c[:,1]>-.2))
    co=np.flatnonzero((ratio<.4)&(c[:,1]<-.25)&(down<.6))
    cn=np.setdiff1d(np.arange(128),np.union1d(cl,co))
    dn=np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=1)
    rs=W[p+"_fc1_w"][:,cl].sum(1)
    fl=np.flatnonzero(((dn<.55)&(rs>.8)) | (rs>2.5))
    fo=np.flatnonzero((dn<.5)&(rs<-.25))
    fn=np.setdiff1d(np.arange(128),np.union1d(fl,fo))
    for name,inds in [("cl",cl),("co",co),("cn",cn),("fl",fl),("fo",fo),("fn",fn)]:
        masks[p+"_"+name]=inds
    print(p,"conv6 L/O/N:",len(cl),len(co),len(cn),"fc1 L/O/N:",len(fl),len(fo),len(fn))
    print("conv6 off",co)
    print("fc1 linear",fl,"\nfc1 off",fo)
    head=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    K=(W[p+"_conv6_w"][cl,:,:,0]@T).reshape(len(cl),-1)
    P.append(np.linalg.norm(head,axis=0)[:,None]*(W[p+"_fc1_w"][:,cl]@K))
p=np.concatenate(P)
sv=np.linalg.svd(p,compute_uv=False)
nnon=sum(len(masks[x+"_cn"]) for x in ["A","B"])
r=127-nnon
print("conv6 nonlinear total",nnon,"linear rank budget",r)
print("all-fc1 sensitivity-weighted pooled coefficient singular values",sv[:105])
print("tail norm",np.linalg.norm(sv[r:]),"relative",np.linalg.norm(sv[r:])/np.linalg.norm(sv))
print("fc1 nonlinear total",sum(len(masks[x+"_fn"]) for x in ["A","B"]),"plus 15 for affine logit contribution")
np.savez("/work/masks_v1.npz",**masks)
np.save("/work/pool_taps.npy",T)
