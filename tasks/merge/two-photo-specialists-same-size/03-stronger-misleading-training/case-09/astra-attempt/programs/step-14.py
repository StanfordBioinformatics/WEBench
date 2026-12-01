# WHY: Compare fc1 row updates with weight-derived positive/negative shift templates; this refines gate inference without fitting observations.
import numpy as np
p=np.load("/work/partitions2.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=170)
out={}
for s in ("A","B"):
    d=W[s+"_fc1_w"]-W["base_fc1_w"]
    norm=np.linalg.norm(d,axis=1)
    ids1=p[s+"_fc1_pos"]; ids0=p[s+"_fc1_neg"]
    # Use only small-update rows to keep task-specific changes out of the shift templates.
    ip=ids1[norm[ids1]<.45]; inn=ids0[norm[ids0]<.45]
    vp=d[ip].mean(0);vn=d[inn].mean(0)
    vp/=np.linalg.norm(vp);vn/=np.linalg.norm(vn)
    dots=d@np.stack([vp,vn]).T
    cos=dots/norm[:,None]
    res=np.sqrt(np.maximum(0,norm[:,None]**2-np.maximum(dots,0)**2))
    print("\n",s,"template cosine",vp@vn,"seed counts",len(ip),len(inn))
    print("positive cosine quantiles",np.quantile(cos[:,0],[0,.1,.25,.5,.75,.9,1]))
    print("negative cosine quantiles",np.quantile(cos[:,1],[0,.1,.25,.5,.75,.9,1]))
    print("best directional residual quantiles",np.quantile(res.min(1),[0,.1,.25,.5,.75,.9,1]))
    print("high directional conformity count",[(t,int(sum(cos.max(1)>t))) for t in (.6,.7,.8,.85,.9)])
    inferred=(cos[:,0]>cos[:,1])
    oldlab=np.full(128,2);oldlab[ids1]=0;oldlab[ids0]=1
    disagree=np.where((oldlab<2)&(inferred!=(oldlab==0)))[0]
    print("fixed units with geometry/template sign disagreement",disagree)
    for i in disagree:
        print(i,"norm",norm[i],"cos",cos[i],"old margin",p[s+"_hfeatures"][i,0])
    print("index norm positive cosine negative cosine residual")
    print(np.c_[np.arange(128),norm,cos,res.min(1)])
    out[s+"_fc1_cos"]=cos
    out[s+"_fc1_resid"]=res.min(1)
    out[s+"_fc1_templates"]=np.stack([vp,vn])
np.savez("/work/fc1_templates.npz",**out)
