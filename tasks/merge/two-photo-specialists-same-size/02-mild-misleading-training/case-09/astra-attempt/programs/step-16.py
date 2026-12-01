# WHY: Measure reinforcement or removal of inherited directions using weight inner products only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
out={}
for p in ["A","B"]:
    for layer in ["conv6","fc1"]:
        b=W["base_"+layer+"_w"].reshape(128,-1)
        a=W[p+"_"+layer+"_w"].reshape(128,-1)
        d=a-b
        proj=np.sum(d*b,axis=1)
        relative=proj/np.sum(b*b,axis=1)
        out[p+"_"+layer+"_parallel"]=proj
        out[p+"_"+layer+"_relative"]=relative
        order=np.argsort(proj)
        print(p,layer,"parallel updates",proj[order])
        print("indices",order)
        print("positive count",np.sum(proj>0))
np.savez("/work/parallel_diagnostics.npz",**out)
