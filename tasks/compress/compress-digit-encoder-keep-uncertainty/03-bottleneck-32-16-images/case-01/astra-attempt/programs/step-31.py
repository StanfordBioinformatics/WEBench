# WHY: Create additional fixed test inputs from supplied images, solely to compare
# existing candidates with EXECUTE. This does not evaluate or fit any network.
import numpy as np, json
from scipy.ndimage import map_coordinates, maximum_filter, minimum_filter
X=np.load("/work/cal.npy").reshape(16,8,8)
yy,xx=np.mgrid[0:8,0:8].astype(float)
sets={k:[] for k in ["row_splice","col_splice","thickness","translation"]}
shifts=[(.5,0),(-.5,0),(0,.5),(0,-.5),(.35,.35),(.35,-.35),(-.35,.35),(-.35,-.35)]
for i,img in enumerate(X):
    other=X[(i+7)%16]
    wy=np.clip((yy-(2.5+(i%2)*.5))/1.5,0,1)
    wx=np.clip((xx-(2.5+(i%2)*.5))/1.5,0,1)
    sets["row_splice"].append((1-wy)*img+wy*other)
    sets["col_splice"].append((1-wx)*img+wx*other)
    filt=(maximum_filter if i%2==0 else minimum_filter)
    local=filt(img,size=(3,1) if (i//2)%2==0 else (1,3),mode="constant",cval=0)
    sets["thickness"].append(.75*img+.25*local)
    dy,dx=shifts[i%8]
    sets["translation"].append(map_coordinates(img,[yy-dy,xx-dx],order=1,mode="constant",cval=0))
for name, images in sets.items():
    arr=np.round(np.clip(np.asarray(images),0,1)*16)/16
    np.save("/work/"+name+"_probes.npy",arr.reshape(16,64))
    print(name,arr.shape,"saved")
finalists=["shrink_smooth__head_angular","smooth_prior__head_angular",
           "shrink_smooth__head_independent"]
json.dump({"datasets":list(sets),"candidates":finalists},
          open("/work/finalist_plan.json","w"),indent=2)
