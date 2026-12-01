# WHY: Compare class-directed spatial spectra using tensor contractions only, without evaluating any input.
import numpy as np
from scipy.fft import dct
z=np.load('/work/weights.npz')
A=z['conv5_w'][:,:,0,:]; B=z['conv6_w'][:,:,:,0]
C=z['fc2_w']-z['fc2_w'].mean(0); F=z['fc1_w']
results={}
for neg in [0,.5,1]:
    E=(C*np.where(C>0,1,neg))@F
    E*=np.where(E>0,1,neg)
    E-=E.mean(0)
    EB=np.einsum('jo,oiv->jiv',E,B)
    K=np.einsum('jov,oih->jivh',EB,A)
    Kf=dct(dct(K,axis=2,norm='ortho'),axis=3,norm='ortho')
    EBf=dct(EB,axis=2,norm='ortho')
    print("negative path factor",neg)
    print("j  Bdc/Bhf Kdc/Kother Hdc/Hhf Vdc/Vhf H/V  top2H/top2V  gainDC gainHF")
    metrics=[]
    for j in range(16):
        q=Kf[j]; e=EBf[j]
        bdc=np.linalg.norm(e[:,0])/np.linalg.norm(e[:,1:])
        both=np.linalg.norm(q[:,0,0])/np.sqrt(np.sum(q*q)-np.sum(q[:,0,0]**2))
        hd=np.linalg.norm(q[:,:,0])/np.linalg.norm(q[:,:,1:])
        vd=np.linalg.norm(q[:,0,:])/np.linalg.norm(q[:,1:,:])
        hv=hd/vd
        top=np.linalg.norm(q[:,:,:2])/np.linalg.norm(q[:,:2,:])
        gd=np.linalg.norm(q[:,0,0])/np.linalg.norm(e[:,0])
        gh=np.linalg.norm(q[:,:,1:])/np.linalg.norm(e)
        metrics.append([bdc,both,hd,vd,hv,top,gd,gh])
        print(j,np.round(metrics[-1],3))
    results[str(neg)]=np.array(metrics)
np.savez('/work/spectral.npz',**results)
print("fc2 class weight norms",np.round(np.linalg.norm(C,axis=1),3))
