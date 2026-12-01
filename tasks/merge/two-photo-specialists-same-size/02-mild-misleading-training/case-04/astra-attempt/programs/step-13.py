# WHY: Construct the merged network by channel packing and algebraic folding of weight-derived linear paths.
import numpy as np
M=np.load("/work/merge_masks.npz")
answer={k[5:]:np.array(v,dtype=np.float64,copy=True)
        for k,v in W.items() if k.startswith("base_")}
answer["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
answer["conv6_b"]=np.zeros(128,dtype=np.float64)
answer["attn_q"]=np.zeros(128,dtype=np.float64)
answer["fc1_w"]=np.zeros((128,128),dtype=np.float64)
answer["fc1_b"]=np.zeros(128,dtype=np.float64)
answer["fc2_w"]=np.zeros((16,128),dtype=np.float64)
answer["fc2_b"]=np.zeros(16,dtype=np.float64)
metadata={}
for group,p in enumerate(["A","B"]):
    ci=M[p+"_conv6_keep"].astype(int)
    hi=M[p+"_fc1_keep"].astype(int)
    li=M[p+"_fc1_linear"].astype(int)
    di=M[p+"_fc1_drop"].astype(int)
    cs=np.arange(group*64,(group+1)*64)
    hs=np.arange(group*64,group*64+57)
    ls=np.arange(group*64+57,(group+1)*64)
    os=np.arange(group*8,(group+1)*8)
    F=W[p+"_fc1_w"]; fb=W[p+"_fc1_b"]
    O=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0,keepdims=True)
    ob=W[p+"_fc2_b"]-W[p+"_fc2_b"].mean()
    answer["conv6_w"][cs]=W[p+"_conv6_w"][ci]
    answer["conv6_b"][cs]=W[p+"_conv6_b"][ci]
    answer["fc1_w"][np.ix_(hs,cs)]=F[np.ix_(hi,ci)]
    answer["fc1_b"][hs]=fb[hi]
    answer["fc2_w"][np.ix_(os,hs)]=O[:,hi]
    L=O[:,li]@F[np.ix_(li,ci)]
    lb=ob+O[:,li]@fb[li]
    u,s,vt=np.linalg.svd(L,full_matrices=False)
    left=u[:,:7]*s[:7]
    right=vt[:7]
    offset=np.full(7,128.,dtype=np.float64)
    answer["fc1_w"][np.ix_(ls,cs)]=right
    answer["fc1_b"][ls]=offset
    answer["fc2_w"][np.ix_(os,ls)]=left
    answer["fc2_b"][os]=lb-left@offset
    print(p,"conv6",len(ci),"nonlinear fc1",len(hi),"folded fc1",len(li),"dropped fc1",len(di),
          "fold reconstruction error",np.linalg.norm(L-left@right))
    metadata[p+"_conv6"]=ci
    metadata[p+"_fc1_nonlinear"]=hi
    metadata[p+"_fc1_linear"]=li
    metadata[p+"_fc1_dropped"]=di
np.savez("/work/answer.npz",**answer)
np.savez("/work/answer_design.npz",**metadata)
print("Saved /work/answer.npz")
print("maximum magnitude",max(np.abs(v).max() for v in answer.values()))
print("all float64 finite",all(v.dtype==np.float64 and np.isfinite(v).all() for v in answer.values()))
