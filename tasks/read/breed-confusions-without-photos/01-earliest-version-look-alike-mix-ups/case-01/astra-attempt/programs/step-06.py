# WHY: Characterize early learned filters and compare their properties with class-derived weight paths.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K=np.array(W["conv1_w"])
lum=K.sum(axis=1)/np.sqrt(3)
freq=np.abs(np.fft.fft2(K,s=(32,32),axes=(-2,-1)))**2
ff=np.fft.fftfreq(32)
fy,fx=np.meshgrid(ff,ff,indexing="ij")
r=np.sqrt(fy*fy+fx*fx)
power=freq.sum(axis=1)
den=power.sum(axis=(1,2))
props={}
props["total_norm"]=np.linalg.norm(K.reshape(32,-1),axis=1)
props["DC_norm"]=np.linalg.norm(K.sum(axis=(2,3)),axis=1)/np.sqrt(15)
props["lum_AC"]=np.linalg.norm((lum-lum.mean(axis=(1,2),keepdims=True)).reshape(32,-1),axis=1)
props["chrom_AC"]=np.sqrt(np.maximum(0,np.sum((K-K.mean(axis=(2,3),keepdims=True))**2,axis=(1,2,3))-props["lum_AC"]**2))
props["frequency"]=np.sum(power*r,axis=(1,2))/den
props["freq_x"]=np.sum(power*fx**2,axis=(1,2))/den
props["freq_y"]=np.sum(power*fy**2,axis=(1,2))/den
print("Properties:",list(props))
for i in range(32):
    print(i, [round(v[i],3) for v in props.values()])
    B=lum[i]/(np.max(np.abs(lum[i]))+1e-12)
    print(np.round(B,1))
P=np.column_stack(list(props.values()))
print("\nContrast path property alignments (each property centered and unit norm):")
P=P-P.mean(axis=0)
P/=np.linalg.norm(P,axis=0)
Z=np.load("/work/centered_paths.npz")
for key in Z:
    X=Z[key]
    print(key,"\n",np.round(X@P,3))
np.savez("/work/filter_properties.npz",**props)
