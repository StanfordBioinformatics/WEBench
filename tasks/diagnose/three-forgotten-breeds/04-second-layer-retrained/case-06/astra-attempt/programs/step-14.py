# WHY: Summarize existing EXECUTE results and independent head-weight statistics; no network is run.
import numpy as np
w=np.load('/work/weights.npz')
a=np.load('/work/pass_2.npz')
print("Saved result keys:",a.files)
key=a.files[0]
L=np.stack([np.load(f'/work/pass_{p}.npz')[key] for p in range(2,9)])
L=np.squeeze(L)
print("Logit bank shape",L.shape)
flat=L.reshape(-1,16)
pred=flat.argmax(1)
selflog=np.diagonal(L,axis1=1,axis2=2)
margins=[]
for j in range(16):
    other=np.delete(L[:,j,:],j,axis=1)
    margins.append(L[:,j,j]-other.max(1))
margins=np.array(margins).T
print('j: own wins, all wins, mean own logit, mean own margin, best margin anywhere, fc2 norm, bias')
for j in range(16):
    maxother=np.delete(flat,j,axis=1).max(1)
    print(j, int((L.argmax(2)[:,j]==j).sum()), int((pred==j).sum()),
          *np.round([selflog[:,j].mean(),margins[:,j].mean(),
                     (flat[:,j]-maxother).max(),
                     np.linalg.norm(w['fc2_w'][j]),w['fc2_b'][j]],3))
print('Mean confusion logits, rounded')
print(np.round(L.mean(0),1))
