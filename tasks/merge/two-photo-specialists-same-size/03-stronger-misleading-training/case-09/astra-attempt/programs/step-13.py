# WHY: Finalize weight-only gate partitions and measure the rank of affine maps after accounting exactly for global average pooling.
import numpy as np
p=np.load("/work/partitions2.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=170)
out={}
for s in ("A","B"):
    for layer,target,feature in (("conv6",48,"cfeatures"),("fc1",56,"hfeatures")):
        x=p[s+"_"+feature]
        groups=[p[s+"_"+layer+"_"+t] for t in ("pos","neg","free")]
        cent=np.stack([x[a].mean(0) for a in groups])
        ds=((x[:,None,:]-cent[None,:,:])**2).sum(2)
        lab=np.zeros(128,dtype=int)
        for j,a in enumerate(groups):lab[a]=j
        own=ds[np.arange(128),lab]
        other=ds.copy();other[np.arange(128),lab]=np.inf
        alt=other.min(1)
        confidence=(alt-own)/(alt+own+1e-12)
        fixed=np.r_[groups[0],groups[1]]
        promote=fixed[np.argsort(confidence[fixed])[:target-len(groups[2])]]
        newfree=np.sort(np.r_[groups[2],promote])
        print(s,layer,"promoted",promote,"confidence",confidence[promote])
        for j,t in enumerate(("pos","neg")):
            ids=np.setdiff1d(groups[j],promote)
            out[s+"_"+layer+"_"+t]=ids
            print(t,len(ids),ids)
        out[s+"_"+layer+"_free"]=newfree
        print("free",len(newfree),newfree)
# Exact linear map from 7 vertical taps to their GAP coefficients at the eight input rows.
T=np.zeros((8,7))
for row in range(8):
    for tap in range(7):
        if 0<=row-tap+3<8:T[row,tap]=1
print("pooling tap matrix",T)
blocks=[]
for s in ("A","B"):
    cp=out[s+"_conv6_pos"]; hp=out[s+"_fc1_pos"]; hf=out[s+"_fc1_free"]
    c=W[s+"_conv6_w"][cp,:,:,0]
    f=W[s+"_fc1_w"]
    o=W[s+"_fc2_w"];o=o-o.mean(0,keepdims=True)
    direct=o[:,hp]@f[hp]
    q=np.r_[np.linalg.norm(o[:,hf],axis=0)[:,None]*f[hf][:,cp], direct[:,cp]]
    m=np.einsum("ai,ick->ack",q,c)
    mp=np.einsum("ack,rk->acr",m,T).reshape(len(q),-1)
    blocks.append(mp)
m=np.concatenate(blocks)
sv=np.linalg.svd(m,compute_uv=False)
print("pooled composed singular values",sv[:70])
print("pooled relative tail errors",[(r,float(np.linalg.norm(sv[r:])/np.linalg.norm(sv))) for r in (16,24,31,40,48,56,64)])
out["pooling_taps"]=T
np.savez("/work/final_partitions.npz",**out)
