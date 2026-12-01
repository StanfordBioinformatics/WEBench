# WHY: Summarize all completed EXECUTE measurements and write the selected three-breed mask.
import numpy as np
from scipy.special import softmax
groups={
 'drawn':[1,2,3,6,7,8,9,48],
 'rendered':[11,12,13,14,20,21,22,47],
 'haired':[23,24,25,42,43,44,45,46],
 'body':[26,27,28,29,34,35,36,37,30,31,32,33,38,39,40,41],
 'texture':[4,5,10,15,16,17,18,19,49,50]
}
names=['Birman','Boxer','British Shorthair','Chihuahua','English Cocker Spaniel',
       'German Shorthaired Pointer','Keeshond','Leonberger','Miniature Pinscher',
       'Newfoundland','Pomeranian','Pug','Russian Blue','Samoyed','Sphynx','Wheaten Terrier']
pet=[];own=[]
for group,ps in groups.items():
    Y=np.stack([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in ps])
    Q=softmax(Y,axis=2)
    if group!='texture':
        pet.append(Y.reshape(-1,16))
        own.append(np.diagonal(Q,axis1=1,axis2=2))
    else:
        T=Y.reshape(-1,16)
    print(group,'samples',Y.shape[0]*16,'wins',np.bincount(Y.argmax(2).ravel(),minlength=16))
Y=np.concatenate(pet); Q=softmax(Y,axis=1); QT=softmax(T,axis=1)
O=np.concatenate(own)
print('\nunit breed | wins | mean pet probability | max pet probability | pet/texture | mean own probability')
for j in range(16):
    print(j,names[j],int((Y.argmax(1)==j).sum()),
          *np.round([Q[:,j].mean(),Q[:,j].max(),Q[:,j].mean()/QT[:,j].mean(),O[:,j].mean()],5))
mask=np.zeros(16,dtype=np.float64)
mask[[0,6,13]]=1.0
np.savez('/work/answer.npz',mask=mask)
print('\nSaved /work/answer.npz',mask,mask.dtype)
# Confirm that no supplied parameter array has been changed in our saved copy.
D=np.load('/work/weights.npz')
print('Saved weight copy matches supplied arrays:',all(np.array_equal(D[k],W[k]) for k in W))
