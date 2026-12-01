# WHY: Inspect inhibited conv2 filters and their unchanged downstream connectivity.
# All calculations are weight statistics and matrix products, with no input or activation evaluation.
import numpy as np
w=np.load('/work/weights.npz'); s=np.load('/work/structural.npz')
A=w['conv2_w'].reshape(64,-1)
pos=(A>0).mean(1)
wp=np.maximum(A,0).sum(1); wn=np.maximum(-A,0).sum(1)
c3norm=np.linalg.norm(w['conv3_w'].transpose(1,0,2,3).reshape(64,-1),axis=1)
D=s['D']
print('Most inhibited channels: channel, positive fraction, positive/negative mass, bias, conv3 column norm')
order=np.argsort(pos)
for k in order[:16]:
    print(int(k),np.round([pos[k],wp[k],wn[k],w['conv2_b'][k],c3norm[k]],4))
print('conv3 column norm quartiles',np.round(np.quantile(c3norm,[0,.25,.5,.75,1]),4))
print('Signed normalized downstream class links for the six most inhibited channels')
for j in range(16):
    print(j,np.round(D[j,order[:6]],4))
# A second purely algebraic connectivity signature: contrast-centered positive path products.
H=w['fc2_w']-w['fc2_w'].mean(0)
B=H.copy()
stages=[w['fc1_w'],s['C6'],s['C5'],np.eye(96)+s['C4'],s['C3']]
for T in stages:
    B=np.maximum(B,0)@T
    B-=B.mean(0,keepdims=True)
    B/=np.maximum(np.linalg.norm(B,axis=1,keepdims=True),1e-12)
print('Contrast-positive path links for those channels')
for j in range(16): print(j,np.round(B[j,order[:6]],4))
