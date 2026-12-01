# WHY: Form input-independent weight-path summaries and compare their associations with first-layer filter properties.
import numpy as np
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def trans(a,mode):
    if mode=="signed": return a
    if mode=="positive": return np.maximum(a,0)
    if mode=="signed_square": return np.sign(a)*a*a
    if mode=="abs": return np.abs(a)
    if mode=="pos_square": return np.maximum(a,0)**2
def matrix(k,mode):
    a=trans(w[f"conv{k}_w"],mode).sum((2,3))
    if k==4:
        b=np.zeros((96,96))
        for g in range(4): b[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=b
    return a
P1=w["conv1_w"]
rgb=P1.sum((2,3))
lum=rgb.sum(1)
red=rgb@np.array([1,0,-1])
green=rgb@np.array([-.5,1,-.5])
norm=np.linalg.norm(P1.reshape(32,-1),axis=1)
texture=np.linalg.norm((P1-P1.mean((2,3),keepdims=True)).reshape(32,-1),axis=1)
# Spectral centroid of each filter's luminance component.
l=P1.sum(1)
sp=np.abs(np.fft.fft2(l,s=(32,32)))**2
fy=np.fft.fftfreq(32)[:,None]; fx=np.fft.fftfreq(32)[None,:]
freq=(sp*np.sqrt(fx**2+fy**2)).sum((1,2))/sp.sum((1,2))
desc=np.stack([lum,red,green,norm,texture,freq],axis=1)
desc=(desc-desc.mean(0))/desc.std(0)
allpaths={}
for mode in ["signed","positive","signed_square","pos_square","abs"]:
    A=w["fc2_w"]@trans(w["fc1_w"],mode)
    for k in [6,5,4,3,2]:
        M=matrix(k,mode)
        if k==4: M=M+np.eye(96)
        M=M/(np.linalg.norm(M,axis=1,keepdims=True)+1e-12)
        A=A@M
        A=A-A.mean(1,keepdims=True)
        A=A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-12)
    allpaths[mode]=A
    print("\n",mode," columns: luminance, red-blue, green, norm, texture, frequency")
    print(A@desc/np.sqrt(32))
    print("Top/bottom conv1 filters per unit:")
    for u in range(12):
        print(u,np.argsort(A[u])[-5:][::-1],np.argsort(A[u])[:5])
np.savez("/work/paths.npz",**allpaths)
print("First-layer filter properties: luminance red-blue green norm texture frequency")
print(np.column_stack([lum,red,green,norm,texture,freq]))
