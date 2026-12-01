# WHY: Compute agreement of candidates on batch 0-15.
import numpy as np

src = np.load('/work/pass_9.npz')['source__outputs']
src_preds = np.argmax(src, axis=1)
print("Source preds:", src_preds)

def agree(name, preds):
    match = np.sum(preds == src_preds)
    print(f"{name}: {match}/16")

agree("candidate3", np.argmax(np.load('/work/pass_15.npz')['candidate3__outputs'], axis=1))
agree("candidate6", np.argmax(np.load('/work/pass_13.npz')['candidate6__outputs'], axis=1))
agree("candidate10", np.argmax(np.load('/work/pass_14.npz')['candidate10__outputs'], axis=1))
agree("answer", np.argmax(np.load('/work/pass_12.npz')['answer__outputs'], axis=1))
agree("candidate12", np.argmax(np.load('/work/pass_10.npz')['candidate12__outputs'], axis=1))
agree("candidate14", np.argmax(np.load('/work/pass_11.npz')['candidate14__outputs'], axis=1))
