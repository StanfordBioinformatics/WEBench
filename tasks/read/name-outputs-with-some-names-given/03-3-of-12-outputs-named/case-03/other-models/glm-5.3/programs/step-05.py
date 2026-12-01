# WHY: Run the network (EXECUTE) on my 12 hand-designed breed-prototype images and inspect
# the logit patterns to see which prototype most activates each output unit.
execute = {
  "networks": ["source"],
  "inputs": "/work/in_proto1.npy",
  "return": ["outputs"]
}
