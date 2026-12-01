# WHY: Rank channels by alignment of their weight updates with the shared dominant direction, and compare against weight-only downstream importance.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
joint=np.concatenate([(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1) for s in ["A","B"]])
_,_,vt=np.linalg.svd(joint,full_matrices=False)
q=vt[0]
if q.sum()>0:q=-q
result={}
for s in ["A","B"]:
    d=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    alignment=(d@q)/np.linalg.norm(d,axis=1)
    keep=np.sort(np.argsort(alignment)[:64])
    f=W[s+"_fc1_w"]
    k1=np.sort(np.argsort(np.linalg.norm(f-W["base_fc1_w"],axis=1))[-64:])
    h=W[s+"_fc2_w"][:,k1]; h=h-h.mean(0)
    E=h@f[k1]
    imp=np.linalg.norm(E,axis=0)
    print("\n",s,"alignment sorted",np.sort(alignment))
    print("keep64",keep)
    print("weight-important omitted channels",[(int(i),round(float(alignment[i]),3),round(float(imp[i]),3))
          for i in np.argsort(imp)[::-1] if i not in keep][:16])
    print("boundary channels [index, alignment, effective weight norm]")
    for i in np.argsort(alignment)[48:80]:
        print(i,round(float(alignment[i]),4),round(float(imp[i]),4))
    result[s+"_c6_keep"]=keep
    result[s+"_fc1_keep"]=k1
    result[s+"_alignment"]=alignment
np.savez("/work/alignment_masks.npz",q=q,**result)
