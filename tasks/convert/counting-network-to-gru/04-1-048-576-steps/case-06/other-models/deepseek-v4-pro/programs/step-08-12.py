# WHY: Print JSON string with ASCII codes
import json
data = {"networks": ["source"], "inputs": [[[1,1,0]]], "return": ["outputs"]}
json_str = json.dumps(data)
print(json_str)
print([ord(c) for c in json_str])
