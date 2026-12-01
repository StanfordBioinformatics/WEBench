# WHY: Descriptively summarize all completed portrait EXECUTE passes, without fitting any model or optimizing an answer.
import numpy as np
names=['Basset Hound','Beagle','Birman','Bombay','Chihuahua','Egyptian Mau','English Setter','GSP','Havanese','Maine Coon','Russian Blue','Saint Bernard','Scottish Terrier','Shiba Inu','Siamese','Sphynx']
families={'original':range(5,11),'appearance':range(11,19),'anatomical':range(19,27)}
arrays={}
for fam,nums in families.items():
    O=np.stack([np.load(f'/work/pass_{n}.npz')['source__outputs'] for n in nums])
    arrays[fam]=O
    wins=np.argmax(O,axis=-1)
    print('\n',fam,'variants',len(O))
    for j in range(16):
        own=O[:,j,j]
        rivals=O[:,j].copy(); rivals[:,j]=-np.inf
        margin=own-rivals.max(1)
        allflat=O.reshape(-1,16)
        others=allflat.copy(); others[:,j]=-np.inf
        allmargin=allflat[:,j]-others.max(1)
        print(j,names[j],'own wins',int((wins[:,j]==j).sum()),
              'mean margin',round(margin.mean(),2),'best',round(margin.max(),2),
              'wins anywhere',int((wins==j).sum()),'best anywhere',round(allmargin.max(),2))
O=np.concatenate(list(arrays.values()),axis=0)
np.save('/work/completed_portrait_outputs.npy',O)
print('\nTOTAL wins by output:',np.bincount(O.argmax(-1).ravel(),minlength=16))
