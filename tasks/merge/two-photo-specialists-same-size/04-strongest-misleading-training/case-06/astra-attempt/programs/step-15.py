# WHY: Construct a fixed weight-only affine-fold design; no execution results enter its masks or coefficients.
import numpy as np
from scipy.cluster.vq import kmeans2
D=np.load("/work/intermediate.npz")
F=D["fc1_w"]; fb=D["fc1_b"]; O=D["fc2_w"]; ob=D["fc2_b"]
prot=[]; positive=[]; negative=[]
for off,s in enumerate(("A","B")):
    delta_c=W[s+"_conv6_w"].reshape(128,-1)-W["base_conv6_w"].reshape(128,-1)
    u,sv,vt=np.linalg.svd(delta_c,full_matrices=False)
    score=u[:,0]*sv[0]
    if score.sum()>0: score=-score
    ctr,lab=kmeans2(score[:,None],2,minit="++",seed=41,iter=100)
    clone=(lab==np.argmin(ctr[:,0]))
    # A direction derived entirely from the common conv6 update mode.
    direction=clone.astype(float)
    fscore=W[s+"_fc1_w"]@direction+W[s+"_fc1_b"]
    importance=np.linalg.norm(W[s+"_fc2_w"]-W[s+"_fc2_w"].mean(axis=0),axis=0)
    change=np.linalg.norm(W[s+"_fc1_w"]-W["base_fc1_w"],axis=1)
    keep=np.sort(np.argsort(change*importance)[-56:])
    remaining=np.setdiff1d(np.arange(128),keep)
    pos=remaining[fscore[remaining]>=0]
    neg=remaining[fscore[remaining]<0]
    prot.extend((off*128+keep).tolist())
    positive.append(off*128+pos); negative.append(off*128+neg)
    print(s,"common-update mask",np.flatnonzero(clone))
    print(s,"kept",keep)
    print(s,"affine positive",pos)
    print(s,"omitted negative",neg)
    print(s,"inferred signed scores of unprotected units",
          np.round(fscore[remaining],3))
# Copy the shared trunk and construct exactly 128 fc1 units.
ans={k[len("base_"):]:np.array(W[k],dtype=np.float64,copy=True)
     for k in W if k.startswith("base_")}
ans["conv6_w"]=D["conv6_w"].copy(); ans["conv6_b"]=D["conv6_b"].copy()
ans["fc1_w"]=np.zeros((128,128)); ans["fc1_b"]=np.zeros(128)
ans["fc2_w"]=np.zeros((16,128)); ans["fc2_b"]=ob.copy()
prot=np.array(prot)
ans["fc1_w"][:112]=F[prot]; ans["fc1_b"][:112]=fb[prot]
ans["fc2_w"][:,:112]=O[:,prot]
for off,pos in enumerate(positive):
    rows=slice(off*8,(off+1)*8); cols=slice(112+off*8,120+off*8)
    L=O[rows,:][:,pos]@F[pos]
    b=O[rows,:][:,pos]@fb[pos]
    # Subtract the same affine function from all eight group logits.
    L-=L.min(axis=0,keepdims=True)
    b-=b.min()
    ans["fc1_w"][cols]=L; ans["fc1_b"][cols]=b
    ans["fc2_w"][rows,cols]=np.eye(8)
ans["attn_q"]=np.zeros(128,dtype=np.float64)
np.savez("/work/affine_fold.npz",**ans)
np.savez("/work/fold_design.npz",protected=prot,
         positive_A=positive[0],positive_B=positive[1],
         negative_A=negative[0],negative_B=negative[1])
print("Saved affine-fold candidate.")
