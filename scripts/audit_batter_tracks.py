"""Rerun the causal tracker on the candidate sample grid for continuity diagnostics."""
from itertools import groupby
import json
import cv2
import numpy as np

from cricketlab.features import CausalCricketTracker
from cricketlab.inference import CricketPredictor
from scripts.compare_batter import OUT, TEST, BUNDLE, table, write_table


def main():
    detector=CricketPredictor(BUNDLE).extractor._get_detector()
    control=table(OUT/"base/results.csv")
    rows=[]
    for r in json.loads((TEST/"manifest.json").read_text())["items"]:
        k=r["clip_id"]
        impact=control[k]["contact_ms"]
        if not impact:
            continue
        cap=cv2.VideoCapture(str(TEST/r["video"]))
        try:
            fps=cap.get(cv2.CAP_PROP_FPS)
            tracker=CausalCricketTracker(int(cap.get(3)),int(cap.get(4)))
            with np.load(OUT/"features"/(k+".npz")) as f:
                times=f["times"]
            indices={round(t*fps/1000) for t in times}
            masks={"bat":[],"ball":[]}
            for i in range(max(indices)+1):
                t=i*1000/fps
                assert t<float(impact)-1e-6
                if not cap.grab(): raise ValueError(k)
                if i not in indices:continue
                ok,frame=cap.retrieve()
                if not ok:raise ValueError(k)
                det=detector.detect(frame,previous_batter_box=tracker.last_batter_box)
                _,bat,_,ball,_=tracker.update(t,det)
                masks["bat"].append(bool(bat))
                masks["ball"].append(bool(ball))
            row=dict(clip_id=k,samples=len(times))
            for name,seq in masks.items():
                gaps=[len(list(group)) for valid,group in groupby(seq) if not valid]
                row[name+"_max_gap"]=max(gaps,default=0)
                row[name+"_gaps"]=len(gaps)
                row[name+"_coverage"]=sum(seq)/len(seq)
            rows.append(row)
            print(k,flush=True)
        finally:
            cap.release()
    write_table(OUT/"tracks.csv",rows)


if __name__=="__main__":
    main()
