# WHY: Form weight-derived directions, not activations for any input, to inspect class-associated low-level structure.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
K={i:np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3)) for i in range(1,7)}
R=np.zeros((96,96))
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24]=K[4][g*24:(g+1)*24]
H=np.asarray(W["fc2_w"])@np.asarray(W["fc1_w"])
H=H-H.mean(axis=0)
F=np.asarray(W["conv1_w"])
print("conv1 DC RGB, spatial centered norm")
for i in range(32):
    print(i,F[i].sum(axis=(1,2)),np.linalg.norm(F[i]-F[i].mean(axis=(1,2),keepdims=True)))
dirs=[]
for residual_scale in [0.25,0.5,1.0]:
    D=H@K[6]@K[5]@(np.eye(96)+residual_scale*R)@K[3]@K[2]
    dirs.append(D)
    P=np.einsum("uc,cihw->uihw",D,F)
    print("residual scale",residual_scale)
    print("normalized conv1 direction", D/np.linalg.norm(D,axis=1,keepdims=True))
    print("effective RGB sums",P.sum(axis=(2,3)))
    print("effective RGB normalized",P.sum(axis=(2,3))/np.linalg.norm(P.reshape(8,-1),axis=1)[:,None])
np.savez("/work/weight_directions.npz",head=H,conv1_dirs=np.stack(dirs))
