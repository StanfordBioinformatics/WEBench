# WHY: Compare units 5 and 7 using early-layer weight motifs and weight-only channel associations.
import numpy as np
A=np.load("/work/weights_copy.npz")
R=np.load("/work/spatial_dictionary_motifs.npz")
I=np.load("/work/inequality_dictionary_motifs.npz")
w1=A["conv1_w"];w2=A["conv2_w"]
motifs={}
for mode in ("signed","positive"):
    v=w2 if mode=="signed" else np.maximum(w2,0)
    M=np.zeros((64,3,11,9))
    for y in range(5):
        for x in range(3):
            M[:,:,2*y:2*y+3,2*x:2*x+5]+=np.einsum("oc,crhw->orhw",v[:,:,y,x],w1)
    motifs[mode]=M
# Frequencies characterize weight motifs, not responses to test inputs.
M=motifs["signed"];gray=M.mean(1)
power=np.abs(np.fft.fft2(gray,axes=(1,2)))**2
fy=np.fft.fftfreq(11)[:,None];fx=np.fft.fftfreq(9)[None,:];f2=fy*fy+fx*fx
rough=(power*f2).sum((1,2))/(power.sum((1,2))+1e-20)
dc=M.sum((2,3));dn=np.sqrt((M*M).sum((1,2,3)))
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
    paths[gate]=d
paths["spatial_ridge"]=R["c2"].reshape(64,16,16,12)[:,4:12,4:12].mean((1,2)).T
paths["inequality_uniform"]=I["c2"].reshape(64,16,16,24)[:,4:12,4:12,:12].mean((1,2)).T
paths["inequality_spot"]=I["c2"].reshape(64,16,16,24)[:,4:12,4:12,12:].mean((1,2)).T
for name,d in paths.items():
    d=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-20)
    stats=d@des
    stats=(stats-stats.mean(0))/(stats.std(0)+1e-20)
    print(name,"brightness,warmth,roughness,high-frequency")
    for u in (5,7,9):print(u,np.round(stats[u],3))
    dz=(d-d.mean(0))/(d.std(0)+1e-20)
    delta=dz[5]-dz[7]
    print("5-preferred",np.argsort(delta)[-6:][::-1],"7-preferred",np.argsort(delta)[:6])
np.savez("/work/second_layer_motifs.npz",descriptors=des,**motifs,**paths)
# Inspect channels ranked differently by the spatial factorization.
d=paths["spatial_ridge"]
d=d/np.linalg.norm(d,axis=1,keepdims=True)
delta=(d[5]-d[7])/np.maximum(d.std(0),1e-20)
sel=np.r_[np.argsort(delta)[-5:][::-1],np.argsort(delta)[:5]]
chars=" .:-=+*#%@"
for c in sel:
    z=gray[c];lo,hi=np.percentile(z,[2,98])
    print("channel",c,"5-minus-7",round(delta[c],2),"RGB DC",np.round(dc[c],2),"descriptors",np.round(des[c],2))
    for row in np.clip((z-lo)/(hi-lo+1e-20)*9,0,9).astype(int):print("".join(chars[t] for t in row))
