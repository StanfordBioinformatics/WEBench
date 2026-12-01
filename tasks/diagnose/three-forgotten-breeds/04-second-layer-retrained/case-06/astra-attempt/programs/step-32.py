# WHY: Analyze saved logits and class-head geometry only; no fitting or network evaluation.
import numpy as np
w=np.load('/work/weights.npz')
key='source__outputs'
families={
 'portraits':np.stack([np.load(f'/work/pass_{p}.npz')[key] for p in range(2,18)]),
 'bodies':np.stack([np.load(f'/work/pass_{p}.npz')[key] for p in range(18,25)])
}
F=w['fc2_w']; F=F-F.mean(0)
cos=F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1))
for name,L in families.items():
    print('\n',name,'sets=',len(L))
    flat=L.reshape(-1,16); mean=L.mean(0)
    print('j: own wins | total wins | mean own logit | mean own margin | preferred source prototype')
    for j in range(16):
        own=L[:,j,j]
        m=own-np.delete(L[:,j,:],j,axis=1).max(1)
        print(j,int((L.argmax(2)[:,j]==j).sum()),int((flat.argmax(1)==j).sum()),
              round(float(own.mean()),3),round(float(m.mean()),3),int(mean[:,j].argmax()))
print('\nUntouched fc2 cosine neighbors')
for j in range(16):
    order=np.argsort(cos[j])[::-1][1:4]
    print(j,[(int(k),round(float(cos[j,k]),3)) for k in order])
