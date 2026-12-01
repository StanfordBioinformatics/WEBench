# WHY: Analyze rank and channel structure directly from weight matrices and their differences.
import numpy as np
D=np.load("/work/source.npz")
def svdesc(label,m):
    s=np.linalg.svd(m,compute_uv=False)
    print(label, "shape",m.shape,"singulars",np.round(s[:20],5),
          "tail",np.round(s[-8:],7),
          "energy ranks", [int(np.searchsorted(np.cumsum(s*s),p*np.sum(s*s))+1) for p in [.5,.9,.99,.999]])
for n in ("conv5_w","conv6_w","fc1_w","fc2_w"):
    m=D["base_"+n].reshape(D["base_"+n].shape[0],-1)
    svdesc("base "+n,m)
for s in ("A","B"):
    for n in ("conv6_w","fc1_w"):
        a=D[s+"_"+n].reshape(128,-1); b=D["base_"+n].reshape(128,-1)
        svdesc(s+" "+n,a); svdesc(s+" delta "+n,a-b)
        print("row norm quantiles",np.round(np.quantile(np.linalg.norm(a,axis=1),[0,.1,.25,.5,.75,.9,1]),5))
        print("delta row quantiles",np.round(np.quantile(np.linalg.norm(a-b,axis=1),[0,.1,.25,.5,.75,.9,1]),5))
    c=D[s+"_fc2_w"]-D[s+"_fc2_w"].mean(axis=0,keepdims=True)
    print(s,"fc2 colnorm quantiles",np.quantile(np.linalg.norm(c,axis=0),[0,.1,.25,.5,.75,.9,1]))
svdesc("A-B conv6", (D["A_conv6_w"]-D["B_conv6_w"]).reshape(128,-1))
svdesc("A-B fc1",D["A_fc1_w"]-D["B_fc1_w"])
for n in ("conv6_w","fc1_w"):
    a=(D["A_"+n]-D["base_"+n]).ravel()
    b=(D["B_"+n]-D["base_"+n]).ravel()
    print(n,"delta cosine",a@b/np.linalg.norm(a)/np.linalg.norm(b))
