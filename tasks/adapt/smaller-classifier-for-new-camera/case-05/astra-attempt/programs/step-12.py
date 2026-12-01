# WHY: Compare two weight-derived scale conventions without evaluating network behavior.
import sys, numpy as np
sys.path.insert(0,"/work")
from transfer_lib import gram,dc,pool_shift
S=np.load("/work/source_weights.npz");O=np.load("/work/weight_offsets.npz")
F=np.load("/work/first_transfer.npz");M=np.load("/work/middle_transfer.npz")
m=np.load("/work/rgb_offset.npy")
b1=S["conv1_b"]+S["conv1_w"].sum((2,3))@m
norm1=np.sqrt(np.diag(F["photo_Gsrc"]))
fold1=np.sqrt(2*np.pi)*np.maximum(O["offset1"]-.5*b1,.04)
b2=S["conv2_b"]+dc(S["conv2_w"],32)@O["offset1"]
norm2=np.sqrt(np.diag(gram(S["conv2_w"],F["Csrc"],1.15,5.)))
fold2=np.sqrt(2*np.pi)*np.maximum(O["offset2"]-.5*b2,.04)
for name,a,b in [("stage1",norm1,fold1),("stage2",norm2,fold2)]:
    print(name,"kernel metric scales",np.quantile(a,[0,.25,.5,.75,1]))
    print(name,"folded-offset scales",np.quantile(b,[0,.25,.5,.75,1]))
    print(name,"ratio",np.quantile(b/a,[0,.25,.5,.75,1]))
print("Parameter count:",sum(np.load("/work/answer.npz")[k].size for k in np.load("/work/answer.npz").files))
