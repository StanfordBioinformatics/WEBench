# WHY: Quantify weight-defined channel groups and their affine similarities; all decompositions use weights only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["A","B"]:
    c=W[p+"_conv6_w"].reshape(128,-1)
    d=c-W["base_conv6_w"].reshape(128,-1)
    u,s,v=np.linalg.svd(d,full_matrices=False)
    coeff=u[:,0]*s[0]
    if coeff.sum()<0: coeff=-coeff
    idx=np.where(coeff>.55)[0]
    print(p,"conv6 high common coeff",len(idx),idx)
    print("conv6 coeff sorted",np.sort(coeff))
    f=W[p+"_fc1_w"]
    d=f-W["base_fc1_w"]
    dn=np.linalg.norm(d,axis=1)
    print(p,"fc1 delta >.5",sum(dn>.5),"sorted",np.sort(dn))
    for title,mat,ii in [("conv6",c,idx),("fc1",f,np.where(dn<.5)[0])]:
        m=mat[ii]
        gram=m@m.T
        norm=np.linalg.norm(m,axis=1)
        cos=gram/(norm[:,None]*norm[None,:])
        print(title,"group raw cosine",np.quantile(cos[np.triu_indices(len(ii),1)],[0,.1,.5,.9,1]))
        print(title,"group mean norm",np.linalg.norm(m.mean(0)),
              "row mean norm",norm.mean(),"mean-row residual norm",np.linalg.norm(m-m.mean(0),axis=1).mean())
        if title=="conv6":
            # Linear weight composition is diagnostic of upstream reachable directions, not an activation evaluation.
            z=m.reshape(-1,128,7)
            composition=np.einsum("oik,ij->okj",z,W["base_conv5_w"].reshape(128,-1)).reshape(len(ii),-1)
            ss=np.linalg.svd(composition,compute_uv=False)
            print("conv6 composed with conv5 weight singulars",ss[:20])
    h=W[p+"_fc2_w"]
    h=h-h.mean(0)
    print("head sum on low-delta fc1",h[:,dn<.5].sum(1),
          "head norm subset",np.linalg.norm(h[:,dn<.5]))
