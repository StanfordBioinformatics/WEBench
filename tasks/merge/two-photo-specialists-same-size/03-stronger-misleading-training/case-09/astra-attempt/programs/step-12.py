# WHY: Stabilize weight-only clustering with mechanism-based initial centers and inspect linear-map singular spectra.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=4,suppress=True,linewidth=170)
old=np.load("/work/partitions.npz")
out={}
for s in ("A","B"):
    f=old[s+"_cfeatures"]
    init=np.array([[1.,0.,1.2],[0.,1.2,.9],[-.1,.2,2.4]])
    cent,lab=kmeans2(f,init,minit="matrix",iter=100)
    print("\n",s,"conv6 centers",cent)
    for j,name in enumerate(("pos","neg","free")):
        ids=np.where(lab==j)[0];out[s+"_conv6_"+name]=ids
        print(name,len(ids),ids)
    delta=W[s+"_fc1_w"]-W["base_fc1_w"]
    pm=(lab==0).astype(float)
    margin=W[s+"_fc1_w"]@pm/np.linalg.norm(W[s+"_fc1_w"],axis=1)
    hf=np.c_[margin,5*np.linalg.norm(delta,axis=1)]
    hc,hl=kmeans2(hf,np.array([[1.2,1.7],[-1.2,1.4],[0.,3.4]]),minit="matrix",iter=100)
    print("fc1 centers",hc)
    for j,name in enumerate(("pos","neg","free")):
        ids=np.where(hl==j)[0];out[s+"_fc1_"+name]=ids
        print(name,len(ids),ids)
    out[s+"_cfeatures"]=f
    out[s+"_hfeatures"]=hf
np.savez("/work/partitions2.npz",**out)
totalfree=sum(len(out[s+"_conv6_free"]) for s in ("A","B"))
totalh=sum(len(out[s+"_fc1_free"]) for s in ("A","B"))
print("\nBudget: nonlinear conv6",totalfree,"linear rank available",128-totalfree,"fc1 nonlinear + direct",totalh+16)
maps=[]
for s in ("A","B"):
    cp=out[s+"_conv6_pos"]; hp=out[s+"_fc1_pos"]; hf=out[s+"_fc1_free"]
    c=W[s+"_conv6_w"].reshape(128,-1)
    f=W[s+"_fc1_w"]
    o=W[s+"_fc2_w"];o=o-o.mean(0,keepdims=True)
    d=o[:,hp]@f[hp]
    # Weight the retained fc1 preactivation rows by the norm of their centered output column.
    fw=np.linalg.norm(o[:,hf],axis=0)
    m=np.r_[fw[:,None]*f[hf][:,cp],d[:,cp]]@c[cp]
    maps.append(m)
m=np.concatenate(maps)
sv=np.linalg.svd(m,compute_uv=False)
print("weighted composed affine map singular values",sv)
print("tail relative Frobenius errors at ranks",[(r,float(np.linalg.norm(sv[r:])/np.linalg.norm(sv))) for r in (16,24,32,40,48,56,64,128-totalfree)])
