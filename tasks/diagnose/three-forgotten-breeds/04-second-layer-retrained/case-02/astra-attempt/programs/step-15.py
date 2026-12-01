# WHY: Summarize existing EXECUTE outputs and independently compute weight-only filter anomaly measures.
import numpy as np
from scipy.fft import dctn
from scipy.stats import rankdata
w=np.load('/work/weights.npz'); p=np.load('/work/path_variants.npz')
names=['Basset','Beagle','Birman','Bombay','Chihuahua','Mau','Setter','GSP','Havanese','MaineCoon','RussianBlue','SaintBernard','Scottie','Shiba','Siamese','Sphynx']
outs=[]
for n in range(5,9):
    z=np.load(f'/work/pass_{n}.npz')
    print('pass',n,'keys',z.files)
    outs.append(z[z.files[0]])
O=np.stack(outs)
print('\nPortrait summaries: class, own mean, own margin mean/max, wins, rank mean')
for j in range(16):
    own=O[:,j,j]; other=O[:,j].copy(); other[:,j]=-np.inf
    margins=own-other.max(1)
    ranks=1+(O[:,j]>own[:,None]).sum(1)
    print(j,names[j],np.round([own.mean(),margins.mean(),margins.max(),(margins>0).sum(),ranks.mean()],3))
C=w['conv2_w']; M=C.reshape(64,-1); norm=np.linalg.norm(M,axis=1)
f={}
f['norm']=norm
f['highfreq']=np.linalg.norm(dctn(C,axes=(2,3),norm='ortho')[:,:,2:,1:].reshape(64,-1),axis=1)
f['rough']=np.sqrt((np.diff(C,axis=2)**2).sum((1,2,3))+(np.diff(C,axis=3)**2).sum((1,2,3)))
f['rough_ratio']=f['rough']/norm
f['dc_ratio']=np.linalg.norm(C.sum((2,3)),axis=1)/norm
f['maxabs']=np.max(np.abs(M),axis=1)
f['negmean']=-M.mean(1)
# Cross-layer scale comparison uses weights only.
nextcol=np.linalg.norm(w['conv3_w'].transpose(1,0,2,3).reshape(64,-1),axis=1)
f['norm_over_next']=norm/nextcol
f['norm_times_next']=norm*nextcol
for key in ['none_positive','row_positive','none_leaky']:
    D=p[key]
    print('\n',key)
    for fn,v in f.items():
        z=(v-v.mean())/v.std()
        s=D@z
        print(fn,np.round(s,2))
np.savez('/work/filter_statistics.npz',**f)
