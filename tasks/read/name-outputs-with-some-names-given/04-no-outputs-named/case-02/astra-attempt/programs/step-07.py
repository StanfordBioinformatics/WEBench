# WHY: Measure signed low-layer color associations from existing weight
# directions, including negative connections. No image responses are computed.
import numpy as np
from scipy.special import ndtr
np.set_printoptions(precision=3,suppress=True,linewidth=140)
C=W["conv1_w"].sum((2,3))
norm=np.linalg.norm(W["conv1_w"].reshape(32,-1),axis=1)
gate=ndtr(W["conv1_b"]/norm)
sources=[
    ("/work/reverse_motifs.npz","plain_"),
    ("/work/reverse_motifs.npz","contrast_"),
    ("/work/center_motifs.npz","False_"),
    ("/work/center_motifs.npz","True_"),
    ("/work/dual_motifs.npz","p0.5_cFalse_")]
for path,tag in sources:
    D=np.load(path)
    key=tag+("level2" if "reverse_motifs" in path else "l2")
    Q=D[key].mean((2,3))
    Q/=np.linalg.norm(Q,axis=1,keepdims=True)+1e-12
    Q-=Q.mean(0)
    rgb=(Q*gate)@C
    # luminance, red-blue ("warmth"), green versus red+blue
    desc=rgb @ np.array([[1/3,1,-.5],[1/3,0,1],[1/3,-1,-.5]])
    desc/=desc.std(0,keepdims=True)+1e-12
    print(tag,"signed last-layer [light,warm,green]\n",desc)
    key=tag+("level3" if "reverse_motifs" in path else "l3")
    Q=np.maximum(D[key],0).mean((2,3))
    Q/=np.linalg.norm(Q,axis=1,keepdims=True)+1e-12
    Q-=Q.mean(0)
    rgb=((Q @ W["conv2_w"].sum((2,3)))*gate)@C
    desc=rgb @ np.array([[1/3,1,-.5],[1/3,0,1],[1/3,-1,-.5]])
    desc/=desc.std(0,keepdims=True)+1e-12
    print(tag,"signed last-two layers [light,warm,green]\n",desc)
