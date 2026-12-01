# WHY: Use weight-only projections and correlations to characterize structured updates and downstream unit importance.
import numpy as np
D=np.load("/work/source_weights.npz")
for layer in ["conv6","fc1"]:
    print("\nLAYER",layer)
    w0=D["base_"+layer+"_w"].reshape(128,-1)
    a=D["A_"+layer+"_w"].reshape(128,-1)
    b=D["B_"+layer+"_w"].reshape(128,-1)
    print("A/B row cosine quantiles",np.quantile(np.sum(a*b,1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1),[0,.1,.25,.5,.75,.9,1]))
    da=a-w0; db=b-w0
    print("delta cross cosine",np.sum(da*db)/np.linalg.norm(da)/np.linalg.norm(db))
    for p,d in [("A",da),("B",db)]:
        u,s,v=np.linalg.svd(d,full_matrices=False)
        print(p,"first right direction positive fraction",np.mean(v[0]>0),
              "abs cosine with constant",abs(np.mean(v[0])*np.sqrt(v.shape[1])))
        if layer=="conv6":
            filt=v[0].reshape(128,7)
            print("first v spatial sums",np.round(filt.sum(0),3))
            print("fc1 input-column centered-output norm and changes:")
            w=D[p+"_fc1_w"]
            out=D[p+"_fc2_w"]; out=out-out.mean(0)
            imp=np.linalg.norm(out@w,axis=0)
            inds=np.argsort(-imp)
            print("top24",[(int(i),round(float(imp[i]),3)) for i in inds[:24]])
        else:
            o=D[p+"_fc2_w"]
            oc=o-o.mean(0)
            imp=np.linalg.norm(oc,axis=0)
            print(p,"fc2 centered column norm quantiles",np.quantile(imp,[0,.1,.25,.5,.75,.9,1]))
            print(p,"fc1 delta norm quantiles",np.quantile(np.linalg.norm(d,axis=1),[0,.1,.25,.5,.75,.9,1]))
            print("fc1 unit table: index row_sum bias delta_norm centered_fc2_column_norm")
            for i in range(128):
                print(i,round(float(D[p+"_fc1_w"][i].sum()),3),
                      round(float(D[p+"_fc1_b"][i]),3),
                      round(float(np.linalg.norm(d[i])),3),round(float(imp[i]),3))
