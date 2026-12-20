"""Prepare score-strip contact sheets for local split review."""
import csv,json,tarfile,hashlib
from pathlib import Path
import cv2,numpy as np
out=Path('runs/batter-scan')
out.mkdir(exist_ok=True,parents=True)
def strip(path,n):
    cap=cv2.VideoCapture(str(path))
    ok,frame=cap.read()
    cap.release()
    if not ok:return None
    h,w=frame.shape[:2]
    line=cv2.resize(frame[int(h*.84):,:int(w*.64)],(465,66))
    return np.hstack([cv2.putText(np.zeros((66,60,3),np.uint8),str(n),(1,39),0,.58,(255,255,255),1,cv2.LINE_AA),line])
def sheet(lines,f):
    while len(lines)%3:lines.append(np.zeros_like(lines[0]))
    cv2.imwrite(str(out/f),np.vstack([np.hstack(lines[i:i+3]) for i in range(0,len(lines),3)]))
test=list(csv.DictReader(open('data/analysis_testset/manifest.csv')))
sheet([strip(Path('data/analysis_testset')/r['video'],i) for i,r in enumerate(test)],'test.jpg')
items=[]
lines=[]
for i in Path('data').glob('*/sources_provenance.json'):
    for r in json.loads(i.read_text(encoding='utf8')):
        if 'member' in r and 'local_mp4' in r and (i.parent/r['local_mp4']).is_file():
            items.append(r['member'])
            lines.append(strip(i.parent/r['local_mp4'],len(lines)))
sheet(lines,'previous.jpg')
lines=[]
records=[]
with tarfile.open(next(Path('data/hf_cricketshot_full').rglob('*.tar.gz')),'r|gz') as tar:
    for member in tar:
        if not member.isfile() or not member.name.lower().endswith('.avi') or '/train/' not in member.name or member.size<4096 or member.name in items:continue
        path=out/f'{len(records)}.avi'
        path.write_bytes(tar.extractfile(member).read())
        img=strip(path,len(records))
        if img is None:continue
        lines.append(img)
        records.append(member.name)
        if len(lines)==60:
            sheet(lines,f'{len(records)//60-1}.jpg')
            lines=[]
            (out/'members.json').write_text(json.dumps(records))
if lines:sheet(lines,f'{len(records)//60}.jpg')
(out/'members.json').write_text(json.dumps(records))

