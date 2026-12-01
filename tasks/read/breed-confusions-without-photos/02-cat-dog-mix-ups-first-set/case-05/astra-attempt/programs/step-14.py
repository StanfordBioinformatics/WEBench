# WHY: Separate color-selective from spatially dominated filters using ratios of weight norms, then recompute weight-direction descriptors.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
W=np.load("/work/source_weights.npz")
K=W["conv1_w"];dc=K.sum((2,3))
sp=np.linalg.norm((K-K.mean((2,3),keepdims=True)).reshape(32,-1),axis=1)
select=np.sum(dc*dc,1)/(np.sum(dc*dc,1)+15*sp**2)
print("color selectivity",np.round(select,3))
chosen=np.argsort(select)[-12:]
print("most color-selective filters",chosen)
print("their RGB coefficients\n",dc[chosen])
datasets={
 "raw":np.load("/work/normalized_paths.npz")["raw"],
 "center":np.load("/work/centered_paths.npz")["center"],
 "positive":np.load("/work/alternate_paths.npz")["possum"],
 "dual6":np.load("/work/depth_dual_frames.npz")["6_0"],
 "dual3":np.load("/work/depth_dual_frames.npz")["3_0"],
 "dual1":np.load("/work/depth_dual_frames.npz")["1_0"],
 "nnls01":np.load("/work/factor_directions.npz")["row_0.1"],
 "nnls03":np.load("/work/factor_directions.npz")["row_0.3"]
}
base=np.c_[dc[:,0]-dc[:,2],dc[:,1]-(dc[:,0]+dc[:,2])/2,dc.sum(1)]
for name,t in datasets.items():
    print(name,"color-filter coefficients\n",t[:,chosen])
    for p in [.5,1]:
        desc=base*select[:,None]**p
        desc/=np.linalg.norm(desc,axis=0)
        print("selectivity power",p,"[warm,green,bright]\n",t@desc)
