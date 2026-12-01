# WHY: Analyze only weight matrices for shared structure, linearity, and low-rank changes.
import numpy as np
for prefix in ["base", "A", "B"]:
    print("\nNETWORK", prefix)
    for layer in ["conv6", "fc1", "fc2"]:
        m = np.asarray(W[f"{prefix}_{layer}_w"]).reshape(W[f"{prefix}_{layer}_w"].shape[0], -1)
        b = np.asarray(W[f"{prefix}_{layer}_b"])
        s = np.linalg.svd(m, compute_uv=False)
        print(layer, "positive%", np.mean(m>0)*100, "bias range", (b.min(), b.max()),
              "\n row norm", np.percentile(np.linalg.norm(m,axis=1),[0,10,25,50,75,90,100]),
              "\n row sum", np.percentile(m.sum(1),[0,10,25,50,75,90,100]),
              "\n positive/row", np.percentile(np.mean(m>0,axis=1),[0,10,25,50,75,90,100]),
              "\n sv", s[::8], "last", s[-5:])
for p,q in [("A","base"),("B","base"),("A","B")]:
    print("\nDIFFERENCE",p,q)
    for layer in ["conv6", "fc1"]:
        a=np.asarray(W[f"{p}_{layer}_w"])
        b=np.asarray(W[f"{q}_{layer}_w"])
        d=(a-b).reshape(a.shape[0],-1)
        s=np.linalg.svd(d,compute_uv=False)
        print(layer,"relative norm",np.linalg.norm(d)/np.linalg.norm(b),
              "row delta quantiles",np.percentile(np.linalg.norm(d,axis=1),[0,10,25,50,75,90,100]),
              "singular",s[::8], "last",s[-5:])
        print("bias delta", np.percentile(W[f"{p}_{layer}_b"]-W[f"{q}_{layer}_b"],[0,10,50,90,100]))
print("conv5 sign%, row sums", np.mean(W["base_conv5_w"]>0)*100,
      np.percentile(W["base_conv5_w"].sum(axis=(1,2,3)),[0,10,25,50,75,90,100]))
