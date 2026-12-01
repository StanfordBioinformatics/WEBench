# WHY: Measure class alignment of conv4 using weight-only linear and positive-path contractions.
import numpy as np
z=np.load('/work/weights.npz')
w4=z['conv4_w']; b4=z['conv4_b']
M4=np.zeros((96,96)); C4=np.zeros((96,96))
for g in range(4):
    M4[g*24:(g+1)*24,g*24:(g+1)*24]=w4[g*24:(g+1)*24].sum((2,3))
    C4[g*24:(g+1)*24,g*24:(g+1)*24]=w4[g*24:(g+1)*24,:,1,1]
A=z['fc2_w']; A=A-A.mean(0)
B=z['fc1_w']; C=z['conv6_w'].sum((2,3)); D=z['conv5_w'].sum((2,3))
paths={'linear':A@B@C@D,
       'relu_back':np.maximum(np.maximum(np.maximum(A@B,0)@C,0)@D,0),
       'pospath':A@np.maximum(B,0)@np.maximum(C,0)@np.maximum(D,0),
       'signed_back':np.maximum(np.maximum(A@B,0)@C,0)@D}
print('Class   fc2norm  fc2bias')
for j in range(16): print(j, round(np.linalg.norm(z['fc2_w'][j]),4), round(z['fc2_b'][j],4))
print('conv4 spatial means')
print(np.round(w4.mean((0,1)),5))
print('conv4 within-filter spatial correlation',np.round(np.corrcoef(w4.reshape(-1,9).T),2))
print('M4 singular values',np.round(np.linalg.svd(M4,compute_uv=False)[:24],3))
for name,P in paths.items():
    P=P-P.mean(0)
    Pn=P/np.maximum(np.linalg.norm(P,axis=1,keepdims=True),1e-12)
    print('\n',name,': class, direction norm, bias alignment, DC quadratic, center quadratic, map norm')
    for j,p in enumerate(Pn):
        print(j,*np.round([np.linalg.norm(P[j]),p@b4,p@M4@p,p@C4@p,np.linalg.norm(p@M4)],4))
np.savez('/work/path_analysis.npz', M4=M4,C4=C4,**paths)
