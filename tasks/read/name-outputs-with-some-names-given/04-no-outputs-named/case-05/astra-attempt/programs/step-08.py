# WHY: Compare class directions with normalized color components of the learned first-layer filters.
import numpy as np
A=np.load("/work/weights_copy.npz")
P=np.load("/work/filter_directions.npz")
F=A["conv1_w"]
rgb=F.sum((2,3))
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for norm_name,den in [
    ("full_filter_norm",np.linalg.norm(F.reshape(32,-1),axis=1)),
    ("dc_norm",np.linalg.norm(rgb,axis=1)),
]:
    R=rgb/den[:,None]
    props=np.c_[R.sum(1),R[:,0]-R[:,2],R[:,1]-(R[:,0]+R[:,2])/2]
    print(norm_name)
    for name in ["center","positive_center","normalize_center"]:
        T=P[name]
        C=T@props
        C/=np.maximum(np.linalg.norm(C,axis=0,keepdims=True),1e-15)
        print(name,"[brightness,warmth,green]\n",C)
# Contrastive similarities within each inferred group, and to the other groups.
D=A["fc2_w"]-A["fc2_w"].mean(0)
H=D@A["fc1_w"]
D=D/np.linalg.norm(D,axis=1,keepdims=True)
H=H/np.linalg.norm(H,axis=1,keepdims=True)
C=(D@D.T+H@H.T)/2
print("Averaged weight cosine, final reference:\n",C)
