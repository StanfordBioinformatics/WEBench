# WHY: Search additional initialization seeds, accepting only weight-tensor matches.
# This computation never evaluates the classifier.
import sys,json,time,multiprocessing as mp
sys.path.insert(0,"/work")
from seed_search import scan_range
lo,hi=35000000,535000000
jobs=[(s,min(s+10000000,hi),"/work/conv1_template.npy",32768)
      for s in range(lo,hi,10000000)]
results=[];found=[];t0=time.time()
pool=mp.get_context("fork").Pool(2)
try:
    for r in pool.imap_unordered(scan_range,jobs):
        results.append(r)
        found += [v for v in r["hits"] if v[0]>.5]
        if found:
            pool.terminate()
            break
    else: pool.close()
finally:
    pool.join()
json.dump({"lo":lo,"hi":hi,"results":results,"found":found},
          open("/work/seed_range_1.json","w"))
print("Completed blocks:",len(results),"of",len(jobs))
print("Best prefix matches:",sorted([r["best"] for r in results],reverse=True)[:10])
print("Full-tensor candidates:",sorted([v for r in results for v in r["hits"]],reverse=True)[:20])
print("Accepted matches:",found)
print("Wall seconds:",time.time()-t0)
