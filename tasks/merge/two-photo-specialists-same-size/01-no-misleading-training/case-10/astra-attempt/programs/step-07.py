# WHY: Compute weight-only pruning criteria from downstream parameter changes and inspect their separation.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
out={}
for s in ("A","B"):
    dw=np.asarray(W[s+"_fc1_w"])-W["base_fc1_w"]
    drow=np.linalg.norm(dw,axis=1)
    dcol=np.linalg.norm(dw,axis=0)
    normcol=np.linalg.norm(W[s+"_fc1_w"],axis=0)
    out[s+"_conv6_score"]=dcol
    # Remove the common direction of row changes, retaining discriminative specialization.
    direction=dw.mean(0); direction/=np.linalg.norm(direction)
    rowres=np.linalg.norm(dw-(dw@direction)[:,None]*direction,axis=1)
    out[s+"_fc1_score"]=rowres
    print("\n",s,"conv6 downstream delta norm sorted:")
    order=np.argsort(dcol)
    for offset in range(0,128,16):
        print([(int(j),round(float(dcol[j]),4),round(float(normcol[j]),4)) for j in order[offset:offset+16]])
    print(s,"fc1 residual ranking near 64-unit cutoff:")
    order=np.argsort(rowres)
    print([(int(j),round(float(rowres[j]),4),round(float(drow[j]),4)) for j in order[48:88]])
    print(s,"fc1 delta row norm ranking near cutoff:")
    order=np.argsort(drow)
    print([(int(j),round(float(drow[j]),4)) for j in order[48:88]])
    print(s,"fc1 centered-head importance near cutoff:")
    head=np.asarray(W[s+"_fc2_w"]); head=head-head.mean(0)
    imp=np.linalg.norm(head,axis=0)*np.linalg.norm(W[s+"_fc1_w"],axis=1)
    print([(int(j),round(float(imp[j]),4)) for j in np.argsort(imp)[48:88]])
np.savez("/work/packing_scores.npz",**out)
