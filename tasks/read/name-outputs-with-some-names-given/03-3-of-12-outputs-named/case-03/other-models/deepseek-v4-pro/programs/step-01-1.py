# WHY: Explore the provided weights to understand their structure and see if we can find patterns linking units to breeds.
import numpy as np

# Assume W is a dict-like object. We'll try to access it.
# Since the environment says "preloaded as read-only arrays in W", we can just use W.
# Let's list the keys first.
print("Keys in W:", list(W.keys()))
for k, v in W.items():
    print(k, v.shape, v.dtype)
