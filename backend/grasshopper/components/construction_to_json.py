import json
if len(_materials) != 1:
    raise ValueError("Connect one HB Opaque Construction")
constr = json.dumps(_materials[0].to_dict())
