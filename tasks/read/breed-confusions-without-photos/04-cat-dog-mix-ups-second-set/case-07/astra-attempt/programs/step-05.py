# WHY: Remove scale-dominated weight directions and compare paired output signatures using weight algebra only.
import numpy as np
w=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=200)
A=w["fc2_w"]-w["fc2_w"].mean(0)
cs=[w[f"conv{i}_w"].sum((2,3)) for i in range(1,7)]
G=np.zeros((96,96))
for g in range(4): G[g*24:g*24+24,g*24:g*24+24]=cs[3][g*24:g*24+24]
chain=[w["fc1_w"],cs[5],cs[4],np.eye(96)+.5*G,cs[2],cs[1]]
K=w["conv1_w"]
dc=K.sum((2,3))
luma=K.mean(1)
norm=np.sqrt((K*K).sum((1,2,3)))
spec=np.abs(np.fft.fft2(luma,s=(16,16)))**2
fy=np.fft.fftfreq(16)[:,None]; fx=np.fft.fftfreq(16)[None,:]
r=np.sqrt(fx*fx+fy*fy)
features=np.column_stack([dc, (spec*(r<.15)).sum((1,2)),(spec*((r>=.15)&(r<.3))).sum((1,2)),(spec*(r>=.3)).sum((1,2))])
features[:,3:]/=features[:,3:].sum(1,keepdims=True)
features[:,:3]/=np.maximum(np.linalg.norm(dc,axis=1,keepdims=True),.25)
print("features columns R G B low mid high")
outs={}
for mode in ["rownorm","whiten025","whiten05","whiten075","deconv_center","deconv_norm","linear_biasgate"]:
    B=A.copy()
    for n,C in enumerate(chain):
        if mode.startswith("whiten"):
            p={"whiten025":.25,"whiten05":.5,"whiten075":.75}[mode]
            U,s,V=np.linalg.svd(C,full_matrices=False)
            s2=s/(s*s+np.median(s*s))**p
            D=(U*s2)@V
        elif mode in ["rownorm","deconv_norm"]:
            D=C/np.maximum(np.linalg.norm(C,axis=1,keepdims=True),1e-10)
        else:D=C
        if mode.startswith("deconv"):
            B=np.maximum(B,0)@D
            if mode=="deconv_center": B-=B.mean(0)
        elif mode=="linear_biasgate":
            bn=["fc1_b","conv6_b","conv5_b","conv4_b","conv3_b","conv2_b"][n]
            gate=1/(1+np.exp(-w[bn]))
            B=(B*gate)@D
        else: B=B@D
        B/=np.maximum(np.linalg.norm(B,axis=1,keepdims=True),1e-10)
    outs[mode]=B
    print("\n",mode)
    print(B@features)
    for i,j in [(0,4),(1,3),(2,6),(5,7)]:
        v=B[i]-B[j]
        print("pair",i,j,"descriptor",v@features,"top",np.argsort(v)[-6:][::-1],"bottom",np.argsort(v)[:6])
np.savez("/work/normalized_associations.npz",**outs)
