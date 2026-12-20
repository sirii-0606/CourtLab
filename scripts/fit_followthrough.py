"""Fit a separate frozen DINOv3 replay classifier on train only."""
import argparse
from pathlib import Path

import numpy as np
from cricketlab.followthrough import swing_features, rank_shots
from cricketlab.inference import CricketPredictor
from cricketlab.storage import read_actions, digest_file
from cricketlab.splits import assert_player_disjoint_splits


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--enable-dino', action='store_true', required=True)
    p.add_argument('--splits', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    parts = {s:read_actions(args.splits / (s+'.jsonl')) for s in ('train','validation','test')}
    print(assert_player_disjoint_splits(parts), flush=True)
    extractor = CricketPredictor(args.bundle).extractor
    assert extractor.enable_dino and extractor.dino_size=='vitb16' and extractor.backend=='real'
    print(extractor.yolo_weights, flush=True)
    for split in ('train','validation'):
        xs, ys = [], []
        for a in parts[split]:
            cam = a.cameras['side']
            path = args.splits / cam.path
            if digest_file(path)!=cam.sha256 or a.split != split:
                raise ValueError(a.action_id)
            if a.player.consent_status!='consented' or ('training' if split=='train' else 'evaluation') not in a.player.permitted_use:
                continue
            if a.labels.shot_type=='unknown' or a.contact_time_ms() is None:
                continue
            v = swing_features(path,a.contact_time_ms(),extractor._get_detector(),extractor._get_visual())
            print(split, a.action_id, v is not None, flush=True)
            if v is not None:
                xs.append(v)
                ys.append(a.labels.shot_type)
        if split=='train':
            mean = np.mean(xs,axis=0)
            x = np.asarray(xs) - mean
            labels, ids = np.unique(ys, return_inverse=True)
            gram = x @ x.T
            weights = x.T @ np.linalg.solve(gram + np.eye(len(x))*np.trace(gram)/len(x)*0.25, np.eye(len(labels))[ids])
            bank = dict(labels=labels,mean=mean,weights=weights)
            np.savez(args.output,**bank)
        else:
            for v,y in zip(xs,ys):
                print(y,rank_shots(v,bank)[:2],flush=True)


if __name__=='__main__':
    main()
