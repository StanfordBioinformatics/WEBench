# WHY: Inspect a refinement criterion computed exclusively from weights: positive incoming updates on retained channels, weighted by head sensitivity.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
m=np.load("/work/packed_weight_masks.npz")
for s in ["A","B"]:
    ch=m[s+"_conv6"]; old=m[s+"_fc1"]
    df=W[s+"_fc1_w"]-W["base_fc1_w"]
    db=W[s+"_fc1_b"]-W["base_fc1_b"]
    h=W[s+"_fc2_w"]; h=h-h.mean(0)
    hn=np.linalg.norm(h,axis=0)
    pos=np.maximum(df,0)
    energy=(pos[:,ch]**2).sum(1)+np.maximum(db,0)**2
    weighted=energy*hn**2
    new=np.sort(np.argsort(weighted)[-64:])
    print("\n",s,"positive-update energy sorted",np.sort(energy))
    print("weighted split neighborhood",np.sort(weighted)[48:80])
    print("added fc1 indices",np.setdiff1d(new,old),"removed",np.setdiff1d(old,new))
    print("changed rows: index, positive energy, headnorm, delta norm, old/new")
    for i in np.union1d(np.setdiff1d(new,old),np.setdiff1d(old,new)):
        print(i,round(energy[i],5),round(hn[i],5),round(np.linalg.norm(df[i]),5),i in old,i in new)
    print("new64",new)
