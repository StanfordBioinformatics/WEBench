# WHY: Analyze paired incoming/outgoing weight updates to refine structural groups using weights only.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=190)
save={}
for s in ["A","B"]:
    D6=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    D1=W[s+"_fc1_w"]-W["base_fc1_w"]
    outgoing=np.linalg.norm(D1,axis=0)
    ratio=np.linalg.norm(W[s+"_fc1_w"],axis=0)/np.linalg.norm(W["base_fc1_w"],axis=0)
    raw=np.linalg.norm(W[s+"_fc1_w"],axis=0)
    u,sv,vt=np.linalg.svd(D6,full_matrices=False)
    pc=D6@vt[:2].T
    print("\n",s,"conv6: index, incoming-delta PCs, outgoing delta norm, outgoing norm ratio, outgoing norm")
    print(np.column_stack([np.arange(128),pc,outgoing,ratio,raw]))
    save[s+"_conv6_outdelta"]=outgoing
    save[s+"_conv6_outratio"]=ratio
    save[s+"_conv6_pc"]=pc
np.savez("/work/outgoing_analysis.npz",**save)
