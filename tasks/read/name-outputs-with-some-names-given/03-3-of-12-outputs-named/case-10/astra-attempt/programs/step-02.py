# WHY: Compare class directions through weight products and construct channel-level
# positive-path summaries. These are weight decompositions, not forward activations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.array(W["fc2_w"])
H=np.array(W["fc1_w"])
def cos(A):
    return A@A.T/np.maximum(np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),1e-20)
for name,A in [("centered fc2", F-F.mean(0)),("fc2 @ fc1",F@H),
               ("positive fc2 @ fc1",np.maximum(F,0)@H)]:
    print(name,"\n",cos(A))
C={}
for i in [1,2,3,5,6]:
    C[i]=np.array(W[f"conv{i}_w"]).sum((2,3))
c4=np.zeros((96,96))
for g in range(4):
    c4[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24].sum((2,3))
C[4]=c4+np.eye(96)
print("conv1 channel RGB spatial sums:\n",C[1])
print("conv1 bias\n",W["conv1_b"])
# Signed linear channel products, and explicitly positive-weight path counts.
R=F-F.mean(0)
saves={}
for method in ["signed","clip_direction","positive_edges"]:
    A=R.copy()
    for name,M in [("fc1",H)]+[(f"conv{i}",C[i]) for i in range(6,0,-1)]:
        if method=="clip_direction":
            A=np.maximum(A,0)@M
        elif method=="positive_edges":
            A=A@np.maximum(M,0)
            # Center across classes to remove class-independent path mass.
            A-=A.mean(0)
        else: A=A@M
        if name=="conv2": saves[method+"_conv1"]=A.copy()
    print(method,"RGB weight summary:\n",A)
    saves[method+"_rgb"]=A
np.savez("/work/path_summaries.npz",**saves)
