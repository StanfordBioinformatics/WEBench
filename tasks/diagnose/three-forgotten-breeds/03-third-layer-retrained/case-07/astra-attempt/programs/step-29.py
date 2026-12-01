# WHY: Summarize existing EXECUTE outputs, and independently decompose weight tensors into class-path directions.
import numpy as np
from scipy.special import softmax
z=np.load('/work/weights.npz')
outs=[]
for k in range(1,25):
    p=np.load(f'/work/pass_{k}.npz')
    if k==1: print("saved result keys",p.files)
    outs.append(p['source__outputs'])
T=np.concatenate(outs[:8])
P=np.stack(outs[8:])
print("Portrait batches: intended class, wins, mean own logit, max own logit, mean probability, main predictions")
for j in range(16):
    q=P[j]; pred=q.argmax(1)
    cnt=np.bincount(pred,minlength=16)
    print(j,int(cnt[j]),round(q[:,j].mean(),2),round(q[:,j].max(),2),
          round(softmax(q,axis=1)[:,j].mean(),3),
          [(int(a),int(cnt[a])) for a in np.argsort(-cnt)[:3]])
print("All-portrait class maxima",np.round(P.reshape(-1,16).max(0),2))
print("All-portrait prediction counts",np.bincount(P.reshape(-1,16).argmax(1),minlength=16))
S={i:z[f'conv{i}_w'].sum((2,3)) for i in range(1,7)}
R=np.zeros((96,96))
for g in range(4): R[g*24:(g+1)*24,g*24:(g+1)*24]=S[4][g*24:(g+1)*24]
C=z['fc2_w']-z['fc2_w'].mean(0)
r=z['conv3_w'].sum((1,2,3))
b=z['conv3_b']
for gate in [0.,.25,.5,1.]:
    A=C@z['fc1_w']@S[6]@S[5]@(np.eye(96)+gate*R)
    U,s,V=np.linalg.svd(A,full_matrices=False)
    print("\nweight path gate",gate,"singular values",np.round(s,2))
    for ridge in [.01,.1,1.]:
        Q=(U*(s/(s*s+ridge*s[0]**2)))@V
        for mu in [.1,.2,.4]:
            alpha=Q@(b+mu*r)
            print("ridge,mu",ridge,mu,"coeff",np.round(alpha,3),"lowest",np.argsort(alpha)[:5])
np.savez('/work/probe_summary.npz',textures=T,portraits=P)
