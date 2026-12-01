# WHY: Partition units by weight-space update signatures and estimate compression ranks, using no network behavior in the partition.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=4,suppress=True,linewidth=170)
out={}
for s in ("A","B"):
    dc=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    df=W[s+"_fc1_w"]-W["base_fc1_w"]
    c0,l0=kmeans2(dc,3,minit="++",seed=12,iter=100)
    p=c0[np.argmax(np.linalg.norm(c0,axis=1))]
    n=c0[np.argmin(c0.mean(1))]
    dirs=np.stack([p,n])
    coeff=dc@np.linalg.pinv(dirs)
    cn=np.linalg.norm(df,axis=0)
    features=np.c_[coeff,cn*3]
    cent,lab=kmeans2(features,3,minit="++",seed=202,iter=100)
    print("\n",s,"joint conv6 centers [p,n,3*col_delta]",cent)
    for j in range(3):
        ids=np.where(lab==j)[0]
        print(j,len(ids),ids)
    pos=np.argmax(cent[:,0])
    neg=np.argmax(cent[:,1])
    free=3-pos-neg
    print("pos neg nonlinear",pos,neg,free)
    out[s+"_conv6_pos"]=np.where(lab==pos)[0]
    out[s+"_conv6_neg"]=np.where(lab==neg)[0]
    out[s+"_conv6_free"]=np.where(lab==free)[0]
    # FC1 geometric sign and update-size indicators.
    positive=(lab==pos).astype(float)
    fm=W[s+"_fc1_w"]@positive/np.linalg.norm(W[s+"_fc1_w"],axis=1)
    fd=np.linalg.norm(df,axis=1)
    hf=np.c_[fm,5*fd]
    hc,hl=kmeans2(hf,3,minit="++",seed=202,iter=100)
    print("joint fc1 centers [signed alignment,5*row_delta]",hc)
    for j in range(3):
        ids=np.where(hl==j)[0]
        print(j,len(ids),ids)
    fp=np.argmax(hc[:,0]); fn=np.argmin(hc[:,0]); ff=3-fp-fn
    print("pos neg nonlinear",fp,fn,ff)
    out[s+"_fc1_pos"]=np.where(hl==fp)[0]
    out[s+"_fc1_neg"]=np.where(hl==fn)[0]
    out[s+"_fc1_free"]=np.where(hl==ff)[0]
    out[s+"_cfeatures"]=features
    out[s+"_hfeatures"]=hf
np.savez("/work/partitions.npz",**out)
