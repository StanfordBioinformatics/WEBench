# WHY: Rank dog-voting rows using only centered weight geometry and parameter outlier scores.
import numpy as np
S=np.load("/work/source_weights.npz")
A=S["fc1_w"]; d=S["fc2_w"][1]-S["fc2_w"][0]
dog=np.flatnonzero(d>.1); cat=np.flatnonzero(d<-.1)
for mode in ["raw","row_centered","column_mean_removed","positive"]:
    if mode=="raw": X=A.copy()
    elif mode=="row_centered": X=A-A.mean(axis=1,keepdims=True)
    elif mode=="column_mean_removed": X=A-A.mean(axis=0,keepdims=True)
    else: X=np.maximum(A,0)
    p=np.average(X[dog],axis=0,weights=d[dog]); p/=np.linalg.norm(p)
    c=np.average(X[cat],axis=0,weights=-d[cat]); c/=np.linalg.norm(c)
    norm=np.linalg.norm(X,axis=1)
    cs=X@c/norm; ds=X@p/norm
    score=(cs-ds)*d
    print("\n",mode,"ranked cat-relative dog directions (row, score, cat cosine, dog cosine)")
    print([(int(i),*np.round([score[i],cs[i],ds[i]],3)) for i in dog[np.argsort(-score[dog])[:20]]])
# Remove a common incoming offset, then compare each row with its nearest same-sign neighbors.
X=A-A.mean(axis=0)
X/=np.linalg.norm(X,axis=1,keepdims=True)
for ids,name in [(dog,"dog"),(cat,"cat")]:
    G=X[ids]@X[ids].T
    np.fill_diagonal(G,-1)
    novelty=1-np.max(G,axis=1)
    strength=abs(d[ids])*np.linalg.norm(A[ids],axis=1)
    score=novelty*strength
    print(name,"novelty x strength",[(int(ids[j]),*np.round([score[j],novelty[j],strength[j]],3)) for j in np.argsort(-score)[:20]])
# Cat/dog output-weight sums for the strongest positive inputs of the candidate outlier.
for i in [52,9,35,18,82,5,55,46]:
    pos=np.maximum(A[i],0)
    print("row",i,"positive norm",round(np.linalg.norm(pos),3),
          "positive overlap cat/dog",
          np.round([np.mean(np.maximum(A[cat],0)@pos),np.mean(np.maximum(A[dog],0)@pos)],3))
