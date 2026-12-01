# WHY: Inspect a fixed 128-group weight-only clustering and its downstream algebraic sensitivity.
import numpy as np
from scipy.cluster.hierarchy import fcluster
np.set_printoptions(precision=4,suppress=True,linewidth=170)
z=np.load("/work/centered_geometry.npz")
lab=fcluster(z["tree"],128,criterion="maxclust")
signature=z["signature"]
F=np.zeros((256,256))
F[:128,:128]=W["A_fc1_w"]; F[128:,128:]=W["B_fc1_w"]
sizes=sorted([(int(np.sum(lab==i)),int(i)) for i in np.unique(lab)],reverse=True)
for size,i in sizes:
    if size<2:continue
    inds=np.where(lab==i)[0]
    ss=signature[inds]
    residual=np.linalg.norm(ss-ss.mean(0))/np.linalg.norm(ss)
    norm=np.linalg.norm(F[:,inds],axis=0)
    print("size",size,"A",inds[inds<128],"B",inds[inds>=128]-128,
          "relative weight scatter",round(residual,3),
          "outgoing individual,sum norms",round(np.linalg.norm(norm),3),round(np.linalg.norm(F[:,inds].sum(1)),3))
print("singletons",sum(size==1 for size,i in sizes))
np.save("/work/conv6_labels_weight.npy",lab)
