"""Flag possible reused broadcasts even when names, encoding and timing differ."""
from scipy.spatial.distance import cdist
import json
from pathlib import Path
import numpy as np
import cv2

def sample(path):
    cap=cv2.VideoCapture(str(path))
    frames=[]
    for i in range(120):
        if not cap.grab():break
        if i%3:continue
        ok, frame=cap.retrieve()
        if ok:
            frames.append(cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),(32,18),interpolation=cv2.INTER_AREA))
    cap.release()
    if not frames:raise ValueError(path)
    return np.asarray(frames,dtype=np.float32).reshape(-1,576)


if __name__=="__main__":
    prior=[]
    for p in Path('data').glob('*/sources_provenance.json'):
        for obj in json.loads(p.read_text()):
            if 'member' in obj and 'local_mp4' in obj and (p.parent/obj['local_mp4']).is_file():
                prior.append(p.parent/obj['local_mp4'])
    prior += [Path('data/analysis_testset')/r['video'] for r in json.load(open('data/analysis_testset/manifest.json'))['items']]
    refs=[sample(p) for p in prior]
    starts=np.cumsum([0]+[len(x) for x in refs[:-1]])
    matrix=np.vstack(refs)
    root=Path("data/batter_cohort")
    for row in json.loads((root/'index.json').read_text()):
        x=sample(root/row['video'])
        d=cdist(x,matrix,"cityblock")/576
        distances=np.median(np.minimum.reduceat(d,starts,axis=1),axis=0)
        j=distances.argmin()
        print(round(float(distances[j]),2),row["action_id"],j,prior[j],flush=True)
