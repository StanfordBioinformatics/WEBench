# WHY: Compose early convolution weights into receptive-field kernels and
# summarize their spectra against weight-derived class directions.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=190)
w1=np.array(W["conv1_w"]);w2=np.array(W["conv2_w"]);w3=np.array(W["conv3_w"])
E2=np.zeros((64,3,11,9))
for y in range(5):
    for x in range(3):
        E2[:,:,2*y:2*y+3,2*x:2*x+5]+=np.einsum("oi,icab->ocab",w2[:,:,y,x],w1)
E3=np.zeros((96,3,27,25))
for y in range(3):
    for x in range(3):
        E3[:,:,8*y:8*y+11,8*x:8*x+9]+=np.einsum("oi,icab->ocab",w3[:,:,y,x],E2)
products=np.load("/work/weight_products.npz")
spatial=np.load("/work/spatial_templates.npz")
out={}
for layer,E in [(2,E2),(3,E3)]:
    ff=np.fft.fft2(E,s=(64,64),axes=(-2,-1))
    eg=np.abs(ff.sum(axis=1)/np.sqrt(3))**2
    ec=(np.abs(ff)**2).sum(axis=1)
    fy=np.fft.fftfreq(64)[:,None];fx=np.fft.fftfreq(64)[None,:]
    r=np.sqrt(fx*fx+fy*fy)
    energy=ec.sum(axis=(1,2))
    masks=[r<.0625,(r>=.0625)&(r<.125),(r>=.125)&(r<.25),r>=.25]
    desc=np.column_stack([eg[:,m].sum(axis=1)/energy for m in masks]+[
        ((ec-eg).sum(axis=(1,2)))/energy,
        (eg*fx**2).sum(axis=(1,2))/energy,
        (eg*fy**2).sum(axis=(1,2))/energy])
    print("LAYER",layer,"columns: gray frequency bands, chromatic fraction, x/y moments")
    ds={}
    if layer==2:
        ds["signed"]=products["signed_conv3"]
        ds["backrect"]=products["backrect_conv3"]
        ds["spatial"]=spatial["center_raw_conv2"].mean(axis=(2,3))
    else:
        ds["signed"]=products["signed_conv4res"]
        ds["backrect"]=products["backrect_conv4res"]
        ds["spatial"]=spatial["center_raw_conv4"].mean(axis=(2,3))
    for mode,d in ds.items():
        d=d/np.maximum(np.abs(d).sum(axis=1,keepdims=True),1e-20)
        z=d@desc
        z=(z-z.mean(axis=0))/np.maximum(z.std(axis=0),1e-20)
        print(mode,"\n",z)
        out[f"L{layer}_{mode}"]=z
np.savez("/work/composed_spectra.npz",**out)
# Also display the trait alignment restricted to the proposed white/brown groups.
a=np.load("/work/trait_alignment.npz")
units=a["units"];maps=a["breeds"][a["maps"]]
sel=np.array([set(m[np.isin(units,[0,8,9])])=={0,6,8} for m in maps])
ix=np.flatnonzero(sel)
print("Trait alignment conditional on the proposed colour-group partition:")
for i in ix[np.argsort(a["mean_base"][ix])[-6:][::-1]]:
    print(round(float(a["mean_base"][i]),3),dict(zip(units,maps[i])))
