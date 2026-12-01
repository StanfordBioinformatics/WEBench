# WHY: Test robustness of colour/texture associations using several fixed algebraic normalizations of the weights.
import numpy as np
W=np.load("/work/weights_copy.npz")
K=np.load("/work/kernel_algebra.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def block4(m):
    b=np.zeros((96,96))
    for g in range(4): b[24*g:24*(g+1),24*g:24*(g+1)]=m[24*g:24*(g+1)]
    return b
def normalize(m,kind):
    if kind=="l1": return m/(np.sum(abs(m),axis=1,keepdims=True)+1e-30)
    if kind=="l2": return m/(np.linalg.norm(m,axis=1,keepdims=True)+1e-30)
    return m
T=W["conv1_w"]; D=T.sum((2,3)); n=np.linalg.norm(T.reshape(32,-1),axis=1)
L=T.sum(1)
p=abs(np.fft.rfft2(L,s=(64,64)))**2
rad=np.sqrt(np.fft.fftfreq(64)[:,None]**2+np.fft.rfftfreq(64)[None,:]**2)
f=(p*rad).sum((1,2))/p.sum((1,2))
feat=np.stack([(D[:,0]-D[:,2])/n,D.sum(1)/n,f,n],axis=1)
feat=(feat-feat.mean(0))/feat.std(0)
allstats={}
for edgekind in ["signed","positive","energy"]:
    for norm in ["none","l1","l2"]:
        for headkind in ["signed","positive"]:
            H=W["fc2_w"].copy()
            if headkind=="signed": H-=H.mean(0)
            else:
                H=np.maximum(H,0)
                H/=H.sum(1,keepdims=True)
            matrices=[]
            m=W["fc1_w"].copy()
            if edgekind=="positive": m=np.maximum(m,0)
            elif edgekind=="energy": m=m*m
            matrices.append(normalize(m,norm))
            for i in [6,5,4,3,2]:
                w=W[f"conv{i}_w"]
                if edgekind=="signed": m=w.sum((2,3))
                elif edgekind=="positive": m=np.maximum(w,0).sum((2,3))
                else: m=(w*w).sum((2,3))
                if i==4: m=block4(m)+np.eye(96)
                matrices.append(normalize(m,norm))
            for m in matrices: H=H@m
            # Remove the shared channel profile before comparing directions.
            H=H-H.mean(0)
            H=H-H.mean(1,keepdims=True)
            H/=np.linalg.norm(H,axis=1,keepdims=True)+1e-30
            stat=H@feat/np.sqrt(32)
            key=f"{edgekind}/{norm}/{headkind}"
            allstats[key]=stat
            print(key,"red-blue",np.round(stat[:,0],3),
                  "3-9",np.round(stat[3]-stat[9],3))
np.savez("/work/path_statistics.npz",**allstats)
print("columns: normalized red-blue, luminance, spectral centroid, kernel norm")
