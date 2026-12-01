# WHY: Summarize EXECUTE results and compare weight-only anomalies across layers.
import numpy as np
z=np.load('/work/weights.npz'); st=np.load('/work/static.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
outs=[]
for k in range(1,9):
    p=np.load(f'/work/pass_{k}.npz')
    if k==1:print('Result keys:',p.files)
    outs.append(p['source__outputs'])
o=np.concatenate(outs).reshape(8,16,16)
print('Portrait summary: intended class, wins/8, mean own logit, mean own margin, usual prediction')
for j in range(16):
    a=o[:,j];own=a[:,j];other=a.copy();other[:,j]=-np.inf
    pred=a.argmax(1)
    print(j,np.sum(pred==j),round(own.mean(),2),round((own-other.max(1)).mean(),2),
          np.bincount(pred,minlength=16).argsort()[-3:][::-1])
print('Across all portraits: class win counts',np.bincount(o.reshape(-1,16).argmax(1),minlength=16))
print('Maximum logits',o.reshape(-1,16).max(0))
print('Mean logits',o.reshape(-1,16).mean(0))
F=z['fc2_w']-z['fc2_w'].mean(0)
D6=F@z['fc1_w']
D5=D6@st['C6']
D4=D5@st['C5']
D3=D4@(np.eye(96)+.5*st['C4'])
allscore=[]
for layer,D in [(3,D3),(4,D4),(5,D5),(6,D6)]:
    a=z[f'conv{layer}_w'].reshape(D.shape[1],-1);b=z[f'conv{layer}_b']
    X=np.stack([np.ones(len(b)),b,np.linalg.norm(a,axis=1)],1)
    P=np.eye(len(b))-X@np.linalg.pinv(X)
    r=P@a.mean(1)
    dc=D@P;dc/=np.linalg.norm(dc,axis=1,keepdims=True)
    score=-(dc@r)/np.linalg.norm(r)
    allscore.append(score)
    print('Layer',layer,'residual SD',r.std(),'class anomaly cosines',score)
    print('Whitened ridge .1 coefficients',np.linalg.solve(dc@dc.T+.1*np.eye(16),score))
print('class | conv3 / conv4 / conv5 / conv6')
print(np.column_stack([np.arange(16),np.stack(allscore,1)]))
np.save('/work/portrait_outputs_8.npy',o)
