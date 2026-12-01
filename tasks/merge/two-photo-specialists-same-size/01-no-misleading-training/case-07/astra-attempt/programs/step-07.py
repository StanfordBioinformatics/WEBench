# WHY: Examine downstream weight-update saliency and classifier column norms, using only supplied weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["A","B"]:
    f=W[p+"_fc1_w"]; f0=W["base_fc1_w"]
    d=f-f0
    v=W[p+"_fc2_w"]; vc=v-v.mean(0,keepdims=True)
    cs=np.linalg.norm(d,axis=0)
    rs=np.linalg.norm(d,axis=1)
    vs=np.linalg.norm(vc,axis=0)
    print("\n",p)
    print("fc1 column delta norms sorted",np.sort(cs))
    print("conv6 descending downstream-update order",np.argsort(-cs))
    print("fc1 row delta norms sorted",np.sort(rs))
    print("fc2 centered column norms sorted",np.sort(vs))
    print("fc1 row-delta / fc2-col-norm correlation",np.corrcoef(rs,vs)[0,1])
    order=np.argsort(-cs)
    m=W[p+"_conv6_w"].reshape(128,-1)
    print("Top conv6 channels [index, downstream delta norm, row mean, bias]:")
    print(np.column_stack([order[:20],cs[order[:20]],m.mean(1)[order[:20]],W[p+"_conv6_b"][order[:20]]]))
    print("fc1 columns least changed: [index, delta, base norm, current norm]")
    small=order[-16:]
    print(np.column_stack([small,cs[small],np.linalg.norm(f0,axis=0)[small],np.linalg.norm(f,axis=0)[small]]))
