# WHY: Compute weight-only class/channel alignments and conv3 decompositions.
import numpy as np
w=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=200)
C=w["conv3_w"]; B=w["conv3_b"]
A4=np.zeros((96,96))
for g in range(4):
    A4[g*24:(g+1)*24,g*24:(g+1)*24]=w["conv4_w"][g*24:(g+1)*24].sum((2,3))
A5=w["conv5_w"].sum((2,3)); A6=w["conv6_w"].sum((2,3))
F1=w["fc1_w"]; F2=w["fc2_w"]; F2=F2-F2.mean(0)
D={}
for residual_scale in [0,0.25,0.5,1]:
    D[str(residual_scale)]=F2@F1@A6@A5@(np.eye(96)+residual_scale*A4)
D["positive_head"]=np.maximum(F2,0)@np.maximum(F1,0)@A6@A5@(np.eye(96)+0.5*A4)
D["signed_head_pos_F1"]=F2@np.maximum(F1,0)@A6@A5@(np.eye(96)+0.5*A4)
flat=C.reshape(96,-1)
U,S,V=np.linalg.svd(flat,full_matrices=False)
print("conv3 singular values", S)
print("conv3 per-channel norms",np.linalg.norm(flat,axis=1))
print("conv3 channel sums",flat.sum(1))
print("conv3 biases",B)
stats=np.stack([flat.mean(1),flat.std(1),np.linalg.norm(flat,axis=1),B],axis=1)
for key,d in D.items():
    dn=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-12)
    print("\nDirection",key,"[mean, std, norm, bias] projections:")
    print(dn@stats)
    print("projection norms onto conv3:", np.linalg.norm(dn@flat,axis=1))
    print("top 5 singular alignments:",dn@U[:,:5])
np.savez("/work/weight_directions.npz",A4=A4,A5=A5,A6=A6,
         **{"D_"+key:d for key,d in D.items()}, U=U,S=S,V=V)
