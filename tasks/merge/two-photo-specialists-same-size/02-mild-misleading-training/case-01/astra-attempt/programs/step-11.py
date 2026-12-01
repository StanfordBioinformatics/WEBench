# WHY: Test filter redundancy and shared low-rank structure using only supplied weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for layer in ["conv6_w","fc1_w"]:
    mats=[]
    for pre in ["base","A","B"]:
        z=W[pre+"_"+layer].reshape(128,-1)
        norm=np.linalg.norm(z,axis=1)
        zn=z/norm[:,None]
        sim=zn@zn.T
        np.fill_diagonal(sim,-1)
        pairs=np.dstack(np.unravel_index(np.argsort(sim.ravel())[-24:],sim.shape))[0]
        print("\n",pre,layer,"max cosine",np.quantile(sim.max(1),[0,.1,.25,.5,.75,.9,1]))
        print("best pairs",[(int(i),int(j),round(float(sim[i,j]),4)) for i,j in pairs if i<j])
        mats.append(z)
    aa,bb=mats[1:]
    sim=(aa/np.linalg.norm(aa,axis=1)[:,None])@(bb/np.linalg.norm(bb,axis=1)[:,None]).T
    print(layer,"cross aligned cosine",np.quantile(np.diag(sim),[0,.1,.25,.5,.75,.9,1]))
    print(layer,"cross best cosine",np.quantile(sim.max(1),[0,.1,.25,.5,.75,.9,1]))
    z=np.concatenate([aa,bb],axis=0)
    s=np.linalg.svd(z,compute_uv=False)
    print(layer,"stacked singular values",s[:24], "middle",s[55:72], "tail",s[-8:])
