# WHY: Aggregate existing EXECUTE outputs, without fitting or generating new inputs from the results.
import numpy as np
from scipy.special import softmax
groups={
 'drawn':[1,2,3,6,7,8,9],
 'rendered':[11,12,13,14,20,21,22],
 'haired':[23,24,25],
 'body':[26,27,28,29,30,31,32,33],
 'texture':[4,5,10,15,16,17,18,19]
}
names=['Birman','Boxer','BritishShorthair','Chihuahua','Cocker','Pointer','Keeshond','Leonberger','MinPinscher','Newfoundland','Pomeranian','Pug','RussianBlue','Samoyed','Sphynx','Wheaten']
allpet=[]
for group,ps in groups.items():
    Y=np.stack([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in ps])
    Q=softmax(Y,axis=2)
    if group!='texture': allpet.append(Y.reshape(-1,16))
    print('\n',group)
    print('wins',np.bincount(Y.argmax(2).ravel(),minlength=16))
    print('mean probabilities',np.round(Q.mean((0,1)),4))
    print('maximum probabilities',np.round(Q.max((0,1)),3))
    if group!='texture':
        own=np.diagonal(Q,axis1=1,axis2=2)
        print('mean own probabilities',np.round(own.mean(0),3))
        print('max own probabilities',np.round(own.max(0),3))
Y=np.concatenate(allpet);Q=softmax(Y,axis=1)
T=np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in groups['texture']])
QT=softmax(T,axis=1)
print('\nCOMBINED: j breed pet-wins mean-pet max-pet mean-texture pet/texture')
for j in range(16):
    print(j,names[j],int((Y.argmax(1)==j).sum()),
          *np.round([Q[:,j].mean(),Q[:,j].max(),QT[:,j].mean(),
                     Q[:,j].mean()/QT[:,j].mean()],4))
np.savez('/work/diagnostic_summary.npz',pet_logits=Y,texture_logits=T)
