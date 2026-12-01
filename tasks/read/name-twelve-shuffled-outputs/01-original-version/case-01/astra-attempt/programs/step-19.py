# WHY: Compare local center-surround structure in conv2–conv1 composite weight kernels, weighted by deep class-row alignments.
import numpy as np, sys
sys.path.insert(0,"/work")
from kernel_tools import contract
F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
pos=lambda x:np.maximum(x,0)
T=pos(pos(F)@W["fc1_w"])
s=np.zeros((8,8));s[3:5,3:5]=.25
T=T[:,:,None,None]*s
T=pos(contract(T,W["conv6_w"],(128,8,8),pad=(3,0)))
T=pos(contract(T,W["conv5_w"],(96,8,8),pad=(0,3)))
T=pos(T+contract(T,W["conv4_w"],(96,8,8),pad=(1,1),groups=4))
T=np.repeat(np.repeat(T,2,axis=2),2,axis=3)/4
T=contract(T,W["conv3_w"],(64,16,16),pad=(2,2),dil=2)
B=pos(T).sum(axis=(2,3))
B/=np.linalg.norm(B,axis=1,keepdims=True)
B-=B.mean(axis=0,keepdims=True)
B/=np.maximum(np.sqrt((B*B).mean(axis=0,keepdims=True)),1e-10)
np.save("/work/conv2_profiles.npy",B)
for mode in ["signed","positive"]:
    a=W["conv2_w"].copy()
    if mode=="positive":a=pos(a)
    K=np.zeros((64,3,11,9))
    for y in range(5):
        for x in range(3):
            K[:,:,2*y:2*y+3,2*x:2*x+5]+=np.einsum("oi,icuv->ocuv",a[:,:,y,x],W["conv1_w"])
    K/=np.maximum(np.linalg.norm(K.reshape(64,-1),axis=1),1e-10)[:,None,None,None]
    gray=K.sum(axis=1)
    center=gray[:,4:7,3:6].mean(axis=(1,2))-gray.mean(axis=(1,2))
    horiz=gray[:,4:7,:].mean(axis=(1,2))-gray.mean(axis=(1,2))
    dc=K.sum(axis=(2,3))
    desc=np.column_stack([center,horiz,dc,dc.sum(axis=1)])
    desc=(desc-desc.mean(axis=0))/desc.std(axis=0)
    scores=B@desc
    scores=(scores-scores.mean(axis=0))/scores.std(axis=0)
    print(mode,"center light, horizontal light, RGB DC, brightness")
    for i in range(12):print(i,scores[i].round(3))
    print("top distinct conv2 filters for pointed units")
    for i in [1,9,10]:
        p=B[i]-B[[j for j in [1,9,10] if j!=i]].mean(axis=0)
        ids=np.argsort(p)[-6:][::-1]
        for k in ids:
            print("unit",i,"filter",k,"distinct",round(p[k],2),"descriptors",desc[k].round(2))
