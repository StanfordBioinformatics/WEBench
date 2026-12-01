# WHY: Build the final fixed-width design and diagnostic files entirely from weights.
import numpy as np
from scipy.cluster.vq import kmeans2
D=np.load("/work/intermediate_refined.npz")
F=D["fc1_w"]; fb=D["fc1_b"]; O=D["fc2_w"]; ob=D["fc2_b"]
prot=[]; positive=[]; negative=[]
for off,s in enumerate(("A","B")):
    dc=W[s+"_conv6_w"].reshape(128,-1)-W["base_conv6_w"].reshape(128,-1)
    u,sv,vt=np.linalg.svd(dc,full_matrices=False)
    common=u[:,0]*sv[0]
    if common.sum()>0: common=-common
    ctr,lab=kmeans2(common[:,None],2,minit="++",seed=41,iter=100)
    direction=(lab==np.argmin(ctr[:,0])).astype(float)
    signed=W[s+"_fc1_w"]@direction+W[s+"_fc1_b"]
    delta=np.linalg.norm(W[s+"_fc1_w"]-W["base_fc1_w"],axis=1)
    out=W[s+"_fc2_w"]-W[s+"_fc2_w"].mean(axis=0)
    importance=np.linalg.norm(out,axis=0)
    margin_scale=np.median(delta)
    priority=delta*importance*(1+2*np.exp(-.5*(signed/margin_scale)**2))
    keep=np.sort(np.argsort(priority)[-56:])
    remaining=np.setdiff1d(np.arange(128),keep)
    pos=remaining[signed[remaining]>=0]
    neg=remaining[signed[remaining]<0]
    prot.extend((off*128+keep).tolist())
    positive.append(off*128+pos); negative.append(off*128+neg)
    print(s,"retained nonlinear",keep)
    print(s,"folded positive",pos)
    print(s,"omitted negative",neg)
ans={k[5:]:np.array(W[k],dtype=np.float64,copy=True)
     for k in W if k.startswith("base_")}
ans["conv6_w"]=D["conv6_w"].copy(); ans["conv6_b"]=D["conv6_b"].copy()
ans["attn_q"]=np.zeros(128,dtype=np.float64)
ans["fc1_w"]=np.zeros((128,128),dtype=np.float64)
ans["fc1_b"]=np.zeros(128,dtype=np.float64)
ans["fc2_w"]=np.zeros((16,128),dtype=np.float64)
ans["fc2_b"]=ob.copy()
prot=np.array(prot)
ans["fc1_w"][:112]=F[prot];ans["fc1_b"][:112]=fb[prot]
ans["fc2_w"][:,:112]=O[:,prot]
for off,pos in enumerate(positive):
    rr=slice(8*off,8*(off+1)); cc=slice(112+8*off,120+8*off)
    L=O[rr,:][:,pos]@F[pos]
    bias=O[rr,:][:,pos]@fb[pos]
    L-=L.min(axis=0,keepdims=True);bias-=bias.min()
    ans["fc1_w"][cc]=L;ans["fc1_b"][cc]=bias
    ans["fc2_w"][rr,cc]=np.eye(8)
np.savez("/work/answer.npz",**ans)
np.savez("/work/final_design.npz",protected=prot,positive_A=positive[0],
         positive_B=positive[1],negative_A=negative[0],negative_B=negative[1])
# Diagnostic candidates isolate the conv6 quotient without compressing fc1.
for off,s in enumerate(("A","B")):
    q={k:v.copy() for k,v in ans.items()}
    q["fc1_w"]=F[off*128:(off+1)*128].copy()
    q["fc1_b"]=fb[off*128:(off+1)*128].copy()
    q["fc2_w"]=np.zeros((16,128))
    q["fc2_b"]=np.zeros(16)
    q["fc2_w"][off*8:(off+1)*8]=W[s+"_fc2_w"]
    q["fc2_b"][off*8:(off+1)*8]=W[s+"_fc2_b"]
    np.savez("/work/diag_"+s+".npz",**q)
print("Saved /work/answer.npz; maximum magnitude",
      max(np.max(np.abs(v)) for v in ans.values()))
print("All tensors float64:",all(v.dtype==np.float64 for v in ans.values()))
