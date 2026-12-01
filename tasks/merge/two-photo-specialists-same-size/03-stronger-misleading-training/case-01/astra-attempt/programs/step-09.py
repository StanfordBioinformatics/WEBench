# WHY: Assess masks and matrix ranks for an algebraic, weight-only compression design.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
d=np.load("/work/decomp.npz")
out={}
for p in ["A","B"]:
    v=W[p+"_conv6_w"].reshape(128,-1)
    dv=v-W["base_conv6_w"].reshape(128,-1)
    c=d[p+"_conv6_coeff"]
    ratio=np.linalg.norm(np.maximum(dv,0),axis=1)/(np.linalg.norm(np.minimum(dv,0),axis=1)+1e-20)
    lin=np.flatnonzero((c[:,0]<-.5)&(c[:,1]>-.2))
    off=np.flatnonzero((ratio<.3)&(c[:,1]<-.3))
    nonlinear=np.setdiff1d(np.arange(128),np.union1d(lin,off))
    print("\n",p,"conv6 linear/off/nonlinear",len(lin),len(off),len(nonlinear))
    print("linear",lin,"\noff",off,"\nnonlinear",nonlinear)
    df=W[p+"_fc1_w"]-W["base_fc1_w"]
    norms=np.linalg.norm(df,axis=1)
    rs=W[p+"_fc1_w"][:,lin].sum(1)
    for threshold in [.45,.5,.55,.6,.65]:
        fl=np.flatnonzero((norms<threshold)&(rs>.8))
        fo=np.flatnonzero((norms<.4)&(rs<-.5))
        fn=np.setdiff1d(np.arange(128),np.union1d(fl,fo))
        print("fc1 delta cutoff",threshold,"linear/off/nonlinear",len(fl),len(fo),len(fn))
    print("fc1 row index: delta norm, restricted row sum")
    print(np.column_stack([np.arange(128), norms,rs]).round(3))
    for name,inds in [("c_lin",lin),("c_off",off),("c_nonlin",nonlinear)]:
        out[p+"_"+name]=inds
np.savez("/work/provisional_masks.npz",**out)
