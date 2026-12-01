# WHY: Construct the stated weight-only pruning-and-packing design, plus independent packing-check references.
import numpy as np
from pathlib import Path
scores=np.load("/work/centering_scores.npz")
names=[k[len("base_"):] for k in W if k.startswith("base_")]
answer={n:np.array(W["base_"+n],dtype=np.float64,copy=True) for n in names}
answer["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
answer["conv6_b"]=np.zeros(128,dtype=np.float64)
answer["fc1_w"]=np.zeros((128,128),dtype=np.float64)
answer["fc1_b"]=np.zeros(128,dtype=np.float64)
answer["fc2_w"]=np.zeros((16,128),dtype=np.float64)
answer["fc2_b"]=np.zeros(16,dtype=np.float64)
selection={}
for j,p in enumerate(["A","B"]):
    c=np.sort(np.argsort(scores[p+"_conv6_score"],kind="stable")[-64:])
    h=np.sort(np.argsort(scores[p+"_fc1_score"],kind="stable")[-64:])
    selection[p+"_conv6"]=c
    selection[p+"_fc1"]=h
    cs=slice(64*j,64*(j+1)); os=slice(8*j,8*(j+1))
    answer["conv6_w"][cs]=W[p+"_conv6_w"][c]
    answer["conv6_b"][cs]=W[p+"_conv6_b"][c]
    answer["fc1_w"][cs,cs]=W[p+"_fc1_w"][np.ix_(h,c)]
    answer["fc1_b"][cs]=W[p+"_fc1_b"][h]
    answer["fc2_w"][os,cs]=W[p+"_fc2_w"][:,h]
    answer["fc2_b"][os]=W[p+"_fc2_b"]

    ref={n:np.array(W["base_"+n],dtype=np.float64,copy=True) for n in names}
    for n in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
        ref[n]=np.array(W[p+"_"+n],dtype=np.float64,copy=True)
    ref["fc1_w"][:,np.setdiff1d(np.arange(128),c)]=0
    ref["fc2_w"]=np.zeros((16,128),dtype=np.float64)
    ref["fc2_b"]=np.zeros(16,dtype=np.float64)
    ref["fc2_w"][np.ix_(np.arange(8*j,8*(j+1)),h)]=W[p+"_fc2_w"][:,h]
    ref["fc2_b"][os]=W[p+"_fc2_b"]
    np.savez("/work/reference_pruned_"+p+".npz",**ref)
    print(p,"conv6 retained score range",scores[p+"_conv6_score"][c].min(),scores[p+"_conv6_score"][c].max())
    print(p,"fc1 retained score range",scores[p+"_fc1_score"][h].min(),scores[p+"_fc1_score"][h].max())
np.savez("/work/selection.npz",**selection)
np.savez("/work/answer.npz",**answer)
for n,a in answer.items():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e6
print("Saved answer:",Path("/work/answer.npz").stat().st_size,"bytes")
print("Exactly 128 conv6 channels, 128 fc1 units, and 16 outputs.")
