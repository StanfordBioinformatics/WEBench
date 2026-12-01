# WHY: Save the measured second-layer weight motifs and a provisional mapping inferred from weight-graph and texture analyses.
import numpy as np
A=np.load("/work/weights_copy.npz")
w1=A["conv1_w"];w2=A["conv2_w"]
M=np.zeros((64,3,11,9))
for y in range(5):
    for x in range(3):
        M[:,:,2*y:2*y+3,2*x:2*x+5]+=np.einsum("oc,crhw->orhw",w2[:,:,y,x],w1)
gray=M.mean(1)
power=np.abs(np.fft.fft2(gray,axes=(1,2)))**2
fy=np.fft.fftfreq(11)[:,None];fx=np.fft.fftfreq(9)[None,:];f2=fy*fy+fx*fx
dc=M.sum((2,3));dn=np.sqrt((M*M).sum((1,2,3)))
rough=(power*f2).sum((1,2))/(power.sum((1,2))+1e-20)
high=(power*(f2>.1)).sum((1,2))/(power.sum((1,2))+1e-20)
des=np.stack([dc.sum(1)/dn,(dc[:,0]-dc[:,2])/dn,rough,high],axis=1)
des=(des-des.mean(0))/des.std(0)
F=A["fc2_w"]-A["fc2_w"].mean(0)
paths={}
for gate in ("signed","positive","contrast"):
    d=F@A["fc1_w"]
    if gate!="signed":d=np.maximum(d,0)
    for i in (6,5,4,3):
        w=A[f"conv{i}_w"].sum((2,3))
        if i==4:
            q=np.eye(96)
            for g in range(4):q[g*24:(g+1)*24,g*24:(g+1)*24]+=w[g*24:(g+1)*24]
            w=q
        d=d@w
        if gate=="positive":d=np.maximum(d,0)
        elif gate=="contrast":d=np.maximum(d-d.mean(0),0)
    paths["path_"+gate]=d
    d=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-20)
    v=d@des;v=(v-v.mean(0))/(v.std(0)+1e-20)
    print(gate,"unit x [brightness,warmth,roughness,high-frequency]\n",np.round(v,2))
np.savez("/work/second_layer_motifs.npz",motifs=M,descriptors=des,**paths)
chars=" .:-=+*#%@"
for c in [5,28,61,14,8,25,41,23]:
    z=gray[c];lo,hi=np.percentile(z,[2,98])
    print("channel",c,"descriptors",np.round(des[c],2))
    for row in np.clip((z-lo)/(hi-lo+1e-20)*9,0,9).astype(int):print("".join(chars[t] for t in row))
mapping=np.array([9,8,4,10,5,2,11,0,1,6,7,3])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),mapping]=1.
np.savez("/work/answer.npz",S=S)
print("Provisional unit-to-listed-breed mapping:",mapping.tolist())
print("All supplied arrays unchanged:",all(np.array_equal(np.asarray(W[k]),A[k]) for k in W))
