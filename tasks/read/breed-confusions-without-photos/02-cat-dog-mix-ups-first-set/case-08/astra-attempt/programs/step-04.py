# WHY: Test robustness of weight-only pair associations and prebuild fixed answer candidates.
import numpy as np
D=np.load("/work/weights_copy.npz")
pairs=[(0,7),(1,2),(3,5),(4,6)]
F=D["fc2_w"]-D["fc2_w"].mean(axis=0)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
for power in [0,0.5,1]:
    for residual in [0.5,1,2]:
        A=F@D["fc1_w"]
        for i in [6,5,4,3,2,1]:
            K=D[f"conv{i}_w"]
            scale=np.sqrt((K*K).sum(axis=(1,2,3)))
            M=K.sum(axis=(2,3))/scale[:,None]**power
            if i==4:
                R=np.eye(96)
                for g in range(4):
                    R[g*24:(g+1)*24,g*24:(g+1)*24]+=residual*M[g*24:(g+1)*24]
                A=A@R
            else:
                A=A@M
        P=np.array([A[a]-A[b] for a,b in pairs])
        P/=np.linalg.norm(P,axis=1,keepdims=True)
        print("normalization",power,"residual",residual,
              "pair RGB differences:\n",P,
              "\ngreen-minus-red/blue",P@np.array([-.5,1,-.5]))
candidates=[]
for flags in range(16):
    f=np.arange(8)
    for k,(a,b) in enumerate(pairs):
        if flags>>k&1:
            f[a],f[b]=b,a
    candidates.append(np.eye(8,dtype=np.float64)[f])
np.savez("/work/fixed_candidates.npz", S=np.stack(candidates), pairs=np.array(pairs))
print("Saved 16 fixed pair-swap candidate score matrices.")
