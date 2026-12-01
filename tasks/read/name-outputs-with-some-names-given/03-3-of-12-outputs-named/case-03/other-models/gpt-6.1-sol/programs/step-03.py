# WHY: Compute class geometry and signed path products of weights; these are not network activations.
import numpy as np
from scipy.cluster.hierarchy import linkage, leaves_list
w=np.load('/work/weights.npz')
F=w['fc2_w']; A=w['fc1_w']
def cos(x):
    return x@x.T/np.maximum(np.linalg.norm(x,axis=1)[:,None]*np.linalg.norm(x,axis=1),1e-20)
def show(label,x):
    print(label,'norms',np.round(np.linalg.norm(x,axis=1),3))
    print(np.round(cos(x),2))
show('fc2 centered',F-F.mean(0))
P=(F-F.mean(0))@A
show('fc2_fc1',P)
mats={}
for i in range(1,7):
    mats[i]=w[f'conv{i}_w'].sum((2,3))
B=np.zeros((96,96))
for g in range(4):
    B[g*24:g*24+24,g*24:g*24+24]=mats[4][g*24:g*24+24]
B+=np.eye(96)
Q=P
for i in [6,5,4,3,2,1]:
    Q=Q@(B if i==4 else mats[i])
    print("path through conv",i,":",np.round(Q,3) if i==1 else "")
    if i in [5,3,2]: show("geometry"+str(i),Q)
print("conv1 color sums")
print(np.round(mats[1],3))
np.savez('/work/pathstats.npz', head=P, residual=B)
