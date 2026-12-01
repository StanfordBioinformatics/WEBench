# WHY: Extend the initialization search over seed values; all scores compare random weight tensors with supplied weights.
import numpy as np, time, sys, json
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.path.insert(0,"/work")
from init_search import search_range
start=time.time()
ranges=[(lo,min(lo+2**26,2**30)) for lo in range(2**24,2**30,2**26)]
done=[]; hits=[]
with ProcessPoolExecutor(max_workers=2) as pool:
    jobs={pool.submit(search_range,lo,hi,65536):(lo,hi) for lo,hi in ranges}
    for job in as_completed(jobs):
        result=job.result()
        done.append(result[:2]); hits.extend(result[2])
        print("completed",result,"seconds",round(time.time()-start,1),flush=True)
        json.dump({"done":[[0,2**24]]+done,"hits":hits},open("/work/search_progress.json","w"))
print("total seconds",time.time()-start)
