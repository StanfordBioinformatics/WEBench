# WHY: Examine fc1 redundancy under parameter-derived channel subsets and adjacent-layer products.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=165)
def cosine_report(m):
    n=np.linalg.norm(m,axis=1)
    q=m/np.maximum(n[:,None],1e-20)
    cos=q@q.T
    np.fill_diagonal(cos,-2)
    return np.quantile(cos.max(1),[0,.25,.5,.75,.9,1]),np.sum(cos.max(1)>.9)
for s in ["A","B"]:
    c=W[s+"_conv6_w"].reshape(128,-1)
    d=c-W["base_conv6_w"].reshape(128,-1)
    f=W[s+"_fc1_w"]
    df=f-W["base_fc1_w"]
    for metric,v in [
        ("positive_c6_update",(d>0).mean(1)),
        ("fc1_column_update",np.linalg.norm(df,axis=0)),
        ("c6_positive_mass",np.maximum(c,0).sum(1)),
        ("c6_sum",c.sum(1)),
    ]:
        for n in [32,48,64,80]:
            ix=np.argsort(v)[-n:]
            a=f[:,ix]
            print(s,metric,n,"fc1 cosine",cosine_report(a),
                  "product cosine",cosine_report(a@c[ix]))
    # Detect nearly constant shifts from BASE within each specialist's output rows.
    carrier=np.argsort(c.sum(1))[-3:]
    order=np.argsort(f[:,carrier].sum(1))
    print(s,"carrier-score boundary (index, score, fc1 update norm)")
    for i in order[55:80]:
        print(int(i),float(f[i,carrier].sum()),float(np.linalg.norm(df[i])))
