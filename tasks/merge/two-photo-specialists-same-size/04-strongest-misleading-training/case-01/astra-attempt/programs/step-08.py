# WHY: Examine weight-only low-rank carrier structure, separating filter directions from biases.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
save={}
for p in ["A","B"]:
    x=W[p+"_conv6_w"].reshape(128,-1)
    u,s,v=np.linalg.svd(x,full_matrices=False)
    coeff=u[:,0]*s[0]
    if np.median(coeff)<0:
        coeff=-coeff; v[0]=-v[0]
    resid=np.linalg.norm(x-coeff[:,None]*v[0],axis=1)
    ids=np.argsort(coeff)
    print("\n",p,"conv6 filter singular values",s[:12])
    print("sorted index, leading coefficient, residual norm")
    print(np.c_[ids,coeff[ids],resid[ids]])
    n=np.linalg.norm(x,axis=1)
    cos=x@x.T/(n[:,None]*n[None,:])
    np.fill_diagonal(cos,-2)
    print("nearest filter cosine quantiles",np.percentile(cos.max(1),[0,25,50,75,90,100]))
    # A fixed top-half split by the dominant filter direction, solely from weights.
    carrier=np.sort(ids[-64:])
    other=np.sort(ids[:64])
    save[p+"_carrier"]=carrier; save[p+"_other"]=other
    z=W[p+"_fc1_w"][:,other]
    print("fc1 norm on other columns quantiles",np.percentile(np.linalg.norm(z,axis=1),[0,10,25,50,75,90,100]))
    print("fc1 restricted singular values",np.linalg.svd(z,compute_uv=False)[:16])
    print("fc1 restricted row norms",np.linalg.norm(z,axis=1))
np.savez("/work/weight_split.npz",**save)
