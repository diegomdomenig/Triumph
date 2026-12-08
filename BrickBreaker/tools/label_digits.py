"""Turn labelled clusters into templates: label_digits.py CLUSTERS_JSON KIND "idx:digit,idx:digit,..." """
import json, os, sys
clusters = json.load(open(sys.argv[1]))
kind = sys.argv[2]
mapping = dict(p.split(":") for p in sys.argv[3].split(","))
os.makedirs(os.path.join(os.path.dirname(__file__) or ".", "digits"), exist_ok=True)
path = os.path.join(os.path.dirname(__file__) or ".", "digits", f"{kind}.json")
existing = json.load(open(path)) if os.path.exists(path) else []
for i, lab in mapping.items():
    existing.append({"label": int(lab), "v": clusters[int(i)]["v"]})
json.dump(existing, open(path, "w"))
print(kind, len(existing), "templates")
