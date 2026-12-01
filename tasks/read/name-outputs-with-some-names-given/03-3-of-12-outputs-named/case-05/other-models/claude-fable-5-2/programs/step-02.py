# WHY: build the first probe file - 16 uniform-colour images (fur/background colours chosen from world knowledge) in standardised pixel space - to test the EXECUTE interface and read each unit's basic colour preference.
import numpy as np
cols = [
 ('white',(245,245,245)), ('cream',(235,225,205)), ('fawn_wheat',(210,180,130)), ('orange',(220,150,80)),
 ('ruddy',(175,105,55)), ('dark_brown',(90,60,40)), ('black',(20,20,20)), ('dark_gray',(70,70,70)),
 ('mid_gray',(128,128,128)), ('light_gray',(190,190,190)), ('grass_green',(90,130,60)), ('sky_blue',(120,170,230)),
 ('snow',(225,235,250)), ('tan_gold',(200,160,100)), ('wood_brown',(150,110,75)), ('brick_red',(150,60,50)),
]
X = np.zeros((16,3,64,64))
for i,(n,c) in enumerate(cols):
    for ch in range(3):
        X[i,ch] = (c[ch]/255.0-0.5)/0.25
np.save('/work/p01_uniform.npy', X.reshape(16,-1))
import json
json.dump([n for n,_ in cols], open('/work/p01_names.json','w'))
print(X.reshape(16,-1).shape, X.min(), X.max())
