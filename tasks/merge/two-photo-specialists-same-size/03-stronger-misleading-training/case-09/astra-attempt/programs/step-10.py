# WHY: Compute weight-only gate indicators and dimensional budgets for an algebraic merge.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=4,suppress=True,linewidth=170)
save={}
for s in ("A","B"):
    dc=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    cc,lab=kmeans2(dc,3,minit="++",seed=12,iter=100)
    # The dominant cluster norm identifies the strongly shifted, positive-gate family.
    jp=np.argmax(np.linalg.norm(cc,axis=1))
    cp=(lab==jp)
    df=W[s+"_fc1_w"]-W["base_fc1_w"]
    u,sv,v=np.linalg.svd(df,full_matrices=False)
    colnorm=np.linalg.norm(df,axis=0)
    # Remove the shared column-update direction estimated from the positive-shift family.
    q=df[:,cp].mean(1); q/=np.linalg.norm(q)
    resid=np.linalg.norm(df-q[:,None]*(q@df)[None,:],axis=0)
    f=W[s+"_fc1_w"]
    direction=cp.astype(float)
    margin=(f@direction)/np.linalg.norm(f,axis=1)
    print("\n",s,"positive-shift cluster",np.where(cp)[0])
    print("fc1 delta col norm sorted",np.sort(colnorm))
    print("fc1 delta residual norm sorted",np.sort(resid))
    print("fc1 geometric margins sorted",np.sort(margin))
    print("fc1 abs margin counts",[(t,int(sum(abs(margin)<t))) for t in (.5,1,1.5,2,2.5,3)])
    print("conv6 col-residual nonlinear counts",[(t,int(sum(resid>t))) for t in (.3,.35,.4,.45,.5,.55,.6)])
    print("index col_delta residual fc1margin")
    print(np.c_[np.arange(128),colnorm,resid,margin])
    save[s+"_positive"]=cp
    save[s+"_colresid"]=resid
    save[s+"_fc1margin"]=margin
np.savez("/work/weight_indicators.npz",**save)
