# WHY: Inspect only supplied pixel data to understand framing and colour; this does not compute network activations.
import numpy as np
x = (np.load("/work/photos.npy") + 2) / 4
names = ["Abyssinian","American Bulldog","American Pit Bull Terrier","Bengal",
         "Boxer","Egyptian Mau","Maine Coon","Staffordshire Bull Terrier"]
ramp = np.array(list(" .,:;irsXA253hMHGS#9B&@"))
for j in [0,2,3,5,6,7]:
    rgb = x[j]
    grey = .299*rgb[0] + .587*rgb[1] + .114*rgb[2]
    small = grey.reshape(32,2,32,2).mean(axis=(1,3))
    print("\n", j, names[j])
    print("RGB means full/centre:",
          np.round(rgb.mean(axis=(1,2)),3),
          np.round(rgb[:,16:48,16:48].mean(axis=(1,2)),3))
    for row in small:
        print("".join(ramp[np.minimum((row*(len(ramp)-1)).astype(int),len(ramp)-1)]))
