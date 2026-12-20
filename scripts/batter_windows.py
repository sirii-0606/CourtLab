"""Offline review aids. Only cutoff indices go into the forecast."""
from pathlib import Path
import cv2
import numpy as np
import json
root=Path('data/batter_cohort')
tmp=Path('runs/batter-scan')
def sheet(video,index):
    cap=cv2.VideoCapture(str(video))
    images=[]
    for i in range(0,49):
        ok,img=cap.read()
        if i%3:continue
        if not ok:
            images.append(np.zeros((100,90,3),np.uint8))
            continue
        h,w=img.shape[:2]
        crop=cv2.resize(img[int(h*.04):int(h*.62),int(w*.35):int(w*.65)],(90,100),interpolation=cv2.INTER_AREA)
        cv2.putText(crop,str(i),(2,97),0,.38,(255,255,255),1,cv2.LINE_AA)
        images.append(crop)
    cap.release()
    return np.hstack([cv2.putText(np.zeros((100,55,3),np.uint8),str(index),(0,55),0,.55,(255,255,255),1,cv2.LINE_AA),*images])
if __name__=='__main__':
    for i,path in enumerate(sorted(root.rglob('BS_*.mp4'))):
        index=int(path.stem.split('_')[1])
        out=tmp/f'win{index}.png'
        if not out.exists():cv2.imwrite(str(out),sheet(path,index))
    if (root/'index.json').is_file():
        rows=json.loads((root/'index.json').read_text())
        for i in range(0,len(rows),10):
            cv2.imwrite(str(tmp/f'w{i//10}.jpg'),np.vstack([cv2.imread(str(tmp/f"win{v['index']}.png")) for v in rows[i:i+10]]))

