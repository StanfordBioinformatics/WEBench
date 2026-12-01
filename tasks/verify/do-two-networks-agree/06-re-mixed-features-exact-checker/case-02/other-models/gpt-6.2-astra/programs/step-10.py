# WHY: Batch the already constructed LP witnesses for comparison, preserving their original weight-derived ranking.
import pickle, numpy as np
rank,_,_=pickle.load(open('/work/extrema.pkl','rb'))
pts=[np.clip(x,-1,1) for ga,k,v,g,x in rank if v*g>1e-8]
for i in range(0,len(pts),8):
    np.save(f'/work/ext{i//8}.npy',np.array(pts[i:i+8]))
print("Positive-extremum witnesses:",len(pts),"in batches of at most 8")
