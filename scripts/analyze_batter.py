"""Single local clip preview. Keeps retrospective evidence out of the forecast."""
import argparse
import json
from pathlib import Path
import numpy as np

from cricketlab.batter_model import prefix, predict
from cricketlab.inference import CricketPredictor
from cricketlab.ingest import ingest_action
from cricketlab.storage import digest_file
from cricketlab.video_analysis import estimate_contact_ms
from scripts.batter_replay import replay
from scripts.extract_batter import BUNDLE, OUT, extract


def load(name):
    with np.load(OUT/name) as f:
        model = dict(f)
    if model["bundle"]!=digest_file(BUNDLE):
        raise ValueError("Extractor changed")
    return model


def public(result):
    return {k:v for k,v in result.items() if not k.startswith("raw_")}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--enable-dino",required=True,action="store_true")
    p.add_argument("--video",type=Path,required=True)
    p.add_argument("--player-id",default="",help="Optional CS_ registry ID from the training index")
    args=p.parse_args()
    player=args.player_id.removeprefix("CS_")
    predictor=CricketPredictor(BUNDLE)
    ext=predictor.extractor
    action=ingest_action(action_id="preview", player_id=args.player_id or "P_UPLOAD",
                         session_id="preview", side_video=args.video, consent_status="restricted")
    cutoff=estimate_contact_ms(predictor,action)
    if cutoff is None:
        print(json.dumps({"status":"unresolved_impact"}))
        return
    data=extract(args.video,cutoff,ext._get_detector(),ext._get_visual())
    x, audit=prefix(data,0)
    forecast=public(predict(load("candidate.npz"),x,player))
    after=public(predict(load("offline_replay.npz"),replay(args.video,cutoff,ext),player))
    print(json.dumps(dict(estimated_contact_ms=cutoff,forecast=forecast,forecast_audit=audit,
                          replay=after,technique="ungraded",contact_quality="unknown"),indent=2))


if __name__=="__main__":
    main()
