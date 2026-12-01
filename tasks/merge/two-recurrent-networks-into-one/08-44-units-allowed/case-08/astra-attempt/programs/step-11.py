# WHY: Prepare EXECUTE batches and a fixed validation manifest; this does not run or fit networks.
import numpy as np,json
x=np.load('/work/inputs64.npy')
for start in range(8,64,8):
    np.save(f'/work/batch8_{start:02d}.npy',x[start:start+8])
manifest={'sources':[[1,0,8]],'candidates':[[2,0,4],[3,4,8]],
          'names':['merge_white','merge_colored','merge_output','merge_instant']}
for j,start in enumerate(range(8,64,8)):
    p=4+3*j
    manifest['sources'].append([p,start,start+8])
    manifest['candidates'].extend([[p+1,start,start+4],[p+2,start+4,start+8]])
with open('/work/validation_manifest.json','w') as f:json.dump(manifest,f,indent=2)
print(manifest)
