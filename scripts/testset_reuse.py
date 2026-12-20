"""Audit visually repeated excerpts without changing the 60-clip benchmark."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.distance import cdist
from scripts.check_batter_duplicates import sample


if __name__=="__main__":
    root=Path("data/analysis_testset")
    items=json.loads((root/"manifest.json").read_text())["items"]
    videos=[sample(root/item["video"]) for item in items]
    hits=[]
    for i,a in enumerate(videos):
        for j,b in enumerate(videos[:i]):
            d=cdist(a,b,'cityblock')/576
            median=np.median(d.min(axis=int(len(a)<=len(b))))
            if median<2:
                hits.append(dict(a=items[i]["clip_id"],b=items[j]["clip_id"],median=float(median)))
    Path("artifacts/batter-refresh/reuse.json").write_text(json.dumps(hits,indent=2))
    print(hits)
