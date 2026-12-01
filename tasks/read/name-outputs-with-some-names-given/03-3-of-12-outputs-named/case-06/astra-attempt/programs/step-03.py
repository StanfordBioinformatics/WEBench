# WHY: Compare several fixed weight-product analyses and summarize color/texture-related filter connections.
import numpy as np
W=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W["fc2_w"]; A-=A.mean(axis=0)
K=W["conv1_w"]; dc=K.sum((2,3))
lum=K.sum(axis=1)
for c in [1,5,7,9,12,17,23,24,27,30]:
    print("conv1 filter",c,"luminance kernel:\n",np.round(lum[c],2),"RGB DC",np.round(dc[c],2))
spec=np.abs(np.fft.fft2(lum,s=(16,16)))**2
fy=np.fft.fftfreq(16)[:,None]; fx=np.fft.fftfreq(16)[None,:]
r=np.sqrt(fy**2+fx**2)
descriptors=np.stack([dc.sum(1), dc[:,0]-dc[:,2],
                     dc[:,0]+dc[:,1]-2*dc[:,2],
                     np.linalg.norm(lum,axis=(1,2)),
                     spec[:,r<.15].mean(1)**.5,
                     spec[:,(r>=.15)&(r<.35)].mean(1)**.5,
                     spec[:,r>=.35].mean(1)**.5],axis=1)
configs=[
 ("raw", "signed", "none"),
 ("row_norm", "signed", "norm"),
 ("row_center", "signed", "center"),
 ("center_norm", "signed", "centernorm"),
 ("remove_svd1", "signed", "svd"),
 ("positive_center", "positive", "center"),
 ("positive_center_norm", "positive", "centernorm"),
 ("positive_remove_svd1", "positive", "svd"),
]
saved={}
for name,sgn,norm in configs:
    def mat(x):
        if sgn=="positive": x=np.maximum(x,0)
        if x.ndim==4: x=x.sum((2,3))
        if "center" in norm: x=x-x.mean(axis=1,keepdims=True)
        if norm=="svd":
            u,s,v=np.linalg.svd(x,full_matrices=False)
            x=x-s[0]*u[:,:1]@v[:1]
        if "norm" in norm: x=x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-20)
        return x
    D=A@mat(W["fc1_w"])
    D=D@mat(W["conv6_w"])
    D=D@mat(W["conv5_w"])
    M=np.zeros((96,96))
    for g in range(4):
        M[24*g:24*(g+1),24*g:24*(g+1)]=mat(W["conv4_w"][24*g:24*(g+1)])
    D=D@(np.eye(96)+M)
    D=D@mat(W["conv3_w"])
    D=D@mat(W["conv2_w"])
    # Row normalization changes only the reporting scale, not a within-row feature comparison.
    D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-20)
    saved[name]=D
    print("\nMETHOD",name)
    print("Columns: brightness-DC, red-blue-DC, yellow-blue-DC, lum-energy, low/mid/high-frequency energy")
    print(np.round(D@descriptors,3))
    for i,j in [(0,1),(0,8),(1,8),(3,9),(4,7),(10,11)]:
        d=D[i]-D[j]
        ix=np.argsort(abs(d))[-5:][::-1]
        print("contrast",i,j,[(int(k),round(d[k],3)) for k in ix])
np.savez("/work/weight_features.npz",**saved,descriptors=descriptors)
