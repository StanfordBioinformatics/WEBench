# WHY: Analyze existing EXECUTE results for the fixed submitted design; no candidate weights are changed.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
src=np.load("/work/pass_1.npz")
cand=np.load("/work/pass_2.npz")
m=np.load("/work/merge_masks.npz")
print("candidate keys",cand.files)
for si,s in enumerate(["A","B"]):
    original=src[s+"__outputs"]
    merged=cand["answer__outputs"][:,si*8:(si+1)*8]
    original_center=original-original.mean(1,keepdims=True)
    merged_center=merged-merged.mean(1,keepdims=True)
    diff=merged_center-original_center
    print("\n",s,"per-image centered-logit RMS",np.sqrt(np.mean(diff**2,axis=1)))
    print(s,"per-image max centered-logit error",np.max(np.abs(diff),axis=1))
    print(s,"original predictions",original.argmax(1))
    print(s,"merged predictions",merged.argmax(1))
    cs,nc,hs,nh,_,_=m[s+"_layout"]
    ids=m[s+"_conv6_nonlinear"]
    cd=cand["answer__conv6"][:,cs:cs+nc]-src[s+"__conv6"][:,ids]
    print(s,"copied conv6 max absolute discrepancy",np.max(np.abs(cd)))
    ids=m[s+"_fc1_nonlinear"]
    hd=cand["answer__fc1"][:,hs:hs+nh]-src[s+"__fc1"][:,ids]
    print(s,"retained fc1 per-image RMS discrepancy",np.sqrt(np.mean(hd**2,axis=1)))
    lin=m[s+"_conv6_linear"]; dead=m[s+"_conv6_dead"]
    print(s,"folded conv6 zero fractions, images 2-7",(src[s+"__conv6"][2:,lin]==0).mean(axis=(1,2,3)))
    print(s,"discarded conv6 means, images 2-7",src[s+"__conv6"][2:,dead].mean(axis=(1,2,3)))
print("All returned candidate arrays finite:",all(np.isfinite(cand[k]).all() for k in cand.files))
print("Candidate maximum carrier fc1 magnitude",np.max(np.abs(cand["answer__fc1"][:,113:])))
