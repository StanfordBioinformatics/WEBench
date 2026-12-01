# WHY: Build a predeclared nuisance-factor grid, without evaluating or optimizing network behavior.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from pathlib import Path
rng=np.random.default_rng(88103)
y,x=np.mgrid[:64,:64].astype(float)
palettes=np.array([[165,105,60],[155,157,151],[115,104,85],[190,150,90]],float)
pnames=["ruddy","silver","dark-gray-brown","gold"]
styles=["isotropic-grain","elongated-fur","spots","rosettes"]
textures=[]; tm=[]
for pi,c in enumerate(palettes):
    for style in range(4):
        for scale in [.65,1.3,2.6,5.2]:
            noise=rng.normal(size=(64,64))
            if style==0:
                field=gaussian_filter(noise,scale)
            elif style==1:
                field=gaussian_filter(noise,(scale*2.4,scale*.35))
            else:
                f=gaussian_filter(noise,scale)
                f=(f-f.mean())/f.std()
                if style==2:
                    field=-gaussian_filter((f>.65).astype(float),max(.25,scale*.2))
                else:
                    field=-np.exp(-((f-.7)/.3)**2)
            field=(field-field.mean())/(field.std()+1e-8)
            for contrast in [.12,.28]:
                shade=.86+.14*np.exp(-((x-26)**2+(y-24)**2)/1200)
                image=np.clip(c[None,None,:]*(1+contrast*field[:,:,None])*shade[:,:,None],0,255)
                textures.append(((image.transpose(2,0,1)/255-.5)/.25).astype(np.float32))
                tm.append([pi,style,scale,contrast])
textures=np.stack(textures)
np.save("/work/scale_texture_meta.npy",np.array(tm))
for b in range(8):
    np.save(f"/work/scale_texture_batch{b:02d}.npy",textures[16*b:16*(b+1)].reshape(16,-1))
# Fixed crops: two silhouettes, every coat and setting, two crop sizes.
old=np.load("/work/geometric_probes.npy")
om=np.load("/work/geometric_meta.npy")
crops=[]; cm=[]
for scene in range(4):
    for shape in [0,5]:
        for coat in range(12):
            i=np.flatnonzero(np.all(om==[scene,shape,coat],axis=1))[0]
            for size in [40.,28.]:
                xx=(x-31.5)*(size/64)+31.5
                yy=(y-31.5)*(size/64)+24.5
                img=np.stack([map_coordinates(old[i,ch],[yy,xx],order=1,mode="reflect") for ch in range(3)])
                crops.append(img.astype(np.float32)); cm.append([scene,shape,coat,size])
crops=np.stack(crops)
np.save("/work/crop_meta.npy",np.array(cm))
for b in range(12):
    np.save(f"/work/crop_batch{b:02d}.npy",crops[16*b:16*(b+1)].reshape(16,-1))
# Face-color cards: independent coat, dark-muzzle extent, blaze width, and brindling.
cards=[]; fm=[]
cols=np.array([[214,210,198],[171,115,65],[43,42,41],[108,116,124]],float)
for pi,c in enumerate(cols):
    for mr in [0.,.20,.35,.50]:
        for blaze in [0.,.08,.16,.28]:
            for brindle in [0,1]:
                noise=gaussian_filter(rng.normal(size=(64,64)),(.4,1.2))
                noise/=noise.std()
                a=np.broadcast_to(c,(64,64,3)).copy()
                if brindle:
                    f=np.sin(x*.95+2*np.sin(y*.17))
                    a*= (1-.52*(.5+.5*f)**5)[:,:,None]
                # A broad head fills the frame; central muzzle, eyes, blaze and chin.
                if mr:
                    d=((x-31.5)/(64*mr))**2+((y-43)/(44*mr))**2
                    mask=np.clip((1.1-d)*6,0,1)
                    a=a*(1-mask[:,:,None])+np.array([39,34,29])*mask[:,:,None]
                if blaze:
                    width=64*blaze*(.45+.55*(y/63)**2)
                    white=np.clip((width-np.abs(x-31.5))*2,0,1)
                    a=a*(1-white[:,:,None])+np.array([220,214,200])*white[:,:,None]
                for ex in [19.5,43.5]:
                    eye=((x-ex)/4.2)**2+((y-24)/2.6)**2
                    a[eye<1]=[52,40,28]
                    pupil=((x-ex)/1.6)**2+((y-24)/2.0)**2
                    a[pupil<1]=[15,14,13]
                    a[(x-ex+.8)**2+(y-23)**2<.65]=[206,201,184]
                nose=((x-31.5)/7.4)**2+((y-40)/4.5)**2
                a[nose<1]=[29,26,24]
                shade=.66+.34*np.sqrt(np.maximum(0,1-((x-31.5)/46)**2-((y-29)/59)**2))
                a=np.clip(a*shade[:,:,None]*(1+.09*noise[:,:,None]),0,255)
                cards.append(((a.transpose(2,0,1)/255-.5)/.25).astype(np.float32))
                fm.append([pi,mr,blaze,brindle])
cards=np.stack(cards)
np.save("/work/facecard_meta.npy",np.array(fm))
for b in range(8):
    np.save(f"/work/facecard_batch{b:02d}.npy",cards[16*b:16*(b+1)].reshape(16,-1))
print("Fixed suites:",textures.shape,crops.shape,cards.shape)
print("Texture palette order:",pnames)
print("Texture styles:",styles)
print("Face-card palettes: white, fawn, black, blue-gray.")
