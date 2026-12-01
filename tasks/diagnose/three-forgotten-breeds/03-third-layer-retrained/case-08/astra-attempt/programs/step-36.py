# WHY: Summarize completed EXECUTE measurements and compute independent coefficient statistics.
import numpy as np
from scipy.special import softmax
W=np.load("/work/weights_copy.npz")
outs=[]
for p in range(1,33):
    d=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Saved output keys:",d.files)
    outs.append(d["source__outputs"])
Y=np.concatenate(outs)
np.save("/work/probe_outputs.npy",Y)
names=["Abyssinian","Beagle","Boxer","Egyptian Mau","Cocker","Pyrenees","Chin","Maine Coon","Persian","Pug","Ragdoll","Russian Blue","Siamese","Sphynx","Wheaten","Yorkshire"]
for sl,title in [(slice(0,256),"textures"),(slice(256,512),"faces")]:
    y=Y[sl]; p=softmax(y,axis=1); yc=y-y.mean(1,keepdims=True)
    wins=np.bincount(y.argmax(1),minlength=16)
    margin=np.empty_like(y)
    for j in range(16): margin[:,j]=y[:,j]-np.max(np.delete(y,j,axis=1),axis=1)
    print("\n",title,"j,wins,mean_p,mean_centered,max_margin,95%margin")
    for j in range(16):
        print(j,names[j],wins[j],*np.round([p[:,j].mean(),yc[:,j].mean(),margin[:,j].max(),np.quantile(margin[:,j],.95)],3))
print("\nFace groups: own wins, own mean logit, own mean probability, top response counts")
for j in range(16):
    y=Y[256+16*j:256+16*(j+1)]
    counts=np.bincount(y.argmax(1),minlength=16)
    print(j,names[j],counts[j],round(y[:,j].mean(),3),round(softmax(y,axis=1)[:,j].mean(),3),
          [(int(k),int(counts[k])) for k in np.argsort(-counts)[:4]])
Dg=np.load("/work/weight_diagnostics.npz")
C,F,K4=Dg["C"],Dg["F"],Dg["K4"]
K5=W["conv5_w"].sum((2,3));K6=W["conv6_w"].sum((2,3))
A=W["conv3_w"].reshape(96,-1)
rownorm=np.linalg.norm(A,axis=1)
print("\nWeight coefficient stats: class, b/rownorm alignment, normalized row-sum alignment, positive/negative energy ratio, spatial-DC energy fraction")
for r in [.25,.5,1.]:
    D=F@K6@K5@(np.eye(96)+r*K4)
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    An=A/rownorm[:,None]
    P=D@An
    ratio=np.linalg.norm(np.maximum(P,0),axis=1)/np.linalg.norm(np.minimum(P,0),axis=1)
    dc=np.linalg.norm(P.reshape(16,64,9).mean(2)*3,axis=1)/np.linalg.norm(P,axis=1)
    print("residual",r)
    for j in range(16):
        print(j,np.round([D[j]@(W["conv3_b"]/rownorm), D[j]@An.sum(1),ratio[j],dc[j]],3))
