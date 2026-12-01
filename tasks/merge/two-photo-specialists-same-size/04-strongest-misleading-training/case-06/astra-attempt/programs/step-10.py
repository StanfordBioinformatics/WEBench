# WHY: Inspect already-returned measurements and weight similarities; no behavioral objective is optimized.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
p=np.load("/work/pass_1.npz")
for s in ("A","B"):
    ids=[0,2,4,12,18,21,26,27,28,29,34,38,52,56,63,78,99,104,114,127]
    print(s,"pooled selected rows\n",p[s+"__pooled"][:,ids])
    ids2=[1,8,10,13,17,26,34,36,50,63,64,72,84,90,95,108,112,118,121,125]
    print(s,"fc1 selected rows\n",p[s+"__fc1"][:,ids2])
    for i in (12,26,52):
        print(s,"conv6",i,"spatial row means\n",p[s+"__conv6"][:,i].mean(axis=2))
    c=np.c_[W[s+"_conv6_w"].reshape(128,-1),W[s+"_conv6_b"]]
    cn=c/np.linalg.norm(c,axis=1)[:,None]
    co=cn@cn.T;np.fill_diagonal(co,-1)
    pairs=np.unravel_index(np.argsort(co.ravel())[-10:],co.shape)
    print("closest augmented-filter pairs",[(int(i),int(j),round(co[i,j],4)) for i,j in zip(*pairs)])
