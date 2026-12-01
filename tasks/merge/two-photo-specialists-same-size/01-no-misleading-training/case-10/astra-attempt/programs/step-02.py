# WHY: Analyze weight matrices and their differences, without evaluating any network.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
for k in ("conv1","conv2","conv3","conv4","conv5","conv6","fc1"):
    a=np.asarray(W["base_"+k+"_w"]); b=np.asarray(W["base_"+k+"_b"])
    print("base",k,"weight norm",np.linalg.norm(a),"bias min/max/norm",b.min(),b.max(),np.linalg.norm(b))
for k in ("conv6_w","fc1_w"):
    mats={s:np.asarray(W[s+"_"+k]).reshape(128,-1) for s in ("base","A","B")}
    for title,a in list(mats.items())+[(s+"-base",mats[s]-mats["base"]) for s in ("A","B")]+[("A-B",mats["A"]-mats["B"])]:
        sv=np.linalg.svd(a,compute_uv=False)
        print(k,title,"SVD",sv[:20],"tail",sv[-8:],"top1,4,8,16 energy", [np.sum(sv[:n]**2)/np.sum(sv**2) for n in (1,4,8,16)])
    for s in ("A","B"):
        rownorm=np.linalg.norm(mats[s],axis=1)
        cos=np.sum(mats[s]*mats["base"],axis=1)/(rownorm*np.linalg.norm(mats["base"],axis=1))
        print(k,s,"rownorm",np.quantile(rownorm,[0,.1,.5,.9,1]),"base rowcos",np.quantile(cos,[0,.1,.5,.9,1]))
for s in ("base","A","B"):
    print(s,"conv6_bias",W[s+"_conv6_b"])
    print(s,"fc1 bias",W[s+"_fc1_b"])
    a=np.asarray(W[s+"_fc1_w"])
    print(s,"fc1 sum rows",np.quantile(a.sum(1),[0,.1,.5,.9,1]),
          "positive fraction",np.mean(a>0),"column norm",np.quantile(np.linalg.norm(a,axis=0),[0,.1,.5,.9,1]))
