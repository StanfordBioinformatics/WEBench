# WHY: Prepare a fixed, label-independent augmentation set for summary measurements.
import numpy as np
x=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
variants=[]
names=[]
for flip in (False,True):
    for dy,dx in [(0,0),(-4,0),(4,0),(0,-4),(0,4)]:
        if not flip and dy==0 and dx==0:
            continue
        z=x[:,:,:,::-1] if flip else x
        pad=np.pad(z,((0,0),(0,0),(4,4),(4,4)),mode="edge")
        variants.append(pad[:,:,4+dy:68+dy,4+dx:68+dx].copy())
        names.append((flip,dy,dx))
a=np.concatenate(variants)
for i in range((len(a)+15)//16):
    np.save(f"/work/aug_{i:02d}.npy",a[16*i:16*(i+1)])
np.save("/work/aug_example_index.npy",np.tile(np.arange(36),len(variants)))
np.save("/work/aug_variants.npy",np.array(names))
print("Variants:",names,"images:",len(a),"batches:",(len(a)+15)//16)
