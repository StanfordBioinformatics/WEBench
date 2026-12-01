# WHY: Extract dominant directions of fine-tuning changes and inspect their relationship to output-weight salience.
import numpy as np
np.set_printoptions(precision=3,linewidth=160,suppress=True)
saved={}
for tag in ["A","B"]:
    print("\n",tag)
    for name in ["conv6_w","fc1_w"]:
        d=(W[tag+"_"+name]-W["base_"+name]).reshape(128,-1)
        u,s,v=np.linalg.svd(d,full_matrices=False)
        if v[0].sum()<0:
            u[:,0]*=-1;v[0]*=-1
        print(name,"delta singulars",s[:12], "first energy fraction",s[0]**2/(s@s))
        print("first right-direction cosine to uniform",v[0].sum()/np.sqrt(v.shape[1]))
        saved[tag+"_"+name+"_scores"]=u[:,0]*s[0]
        saved[tag+"_"+name+"_direction"]=v[0]
        if name=="fc1_w":
            inds=np.argsort(-np.abs(v[0]))[:24]
            print("fc1 direction largest coordinates",np.c_[inds,v[0,inds]])
            out=W[tag+"_fc2_w"]-W[tag+"_fc2_w"].mean(0)
            print("fc1 index, dominant delta score, delta row sum, centered outgoing norm")
            print(np.c_[np.arange(128),u[:,0]*s[0],d.sum(1),np.linalg.norm(out,axis=0)])
np.savez("/work/weight_directions.npz",**saved)
