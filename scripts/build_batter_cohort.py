"""Local cohort from unused train members, with independent Cricsheet score joins.

Run scan_batting_archive and resolve_scoreboards first. Use only the frozen
score-strip review list. Never infer shot quality from a scoring outcome.
"""
from pathlib import Path
import json,csv
from collections import defaultdict

from cricketlab.storage import digest_file, write_json, write_actions,read_actions
from cricketlab.ingest import ingest_action, probe_video
from cricketlab.schemas import ReviewStatus, OutcomeLabel, Visibility
from cricketlab.splits import assert_player_disjoint_splits
from scripts.fetch_online_datasets import HF_SHOT_MAP,_transcode_to_mp4
from scripts.build_analysis_testset import _collect_used

ROOT=Path('data/batter_cohort')
SCAN=Path('runs/batter-scan')
# Scoreboard team and tournament disambiguate non-unique totals.
TEST_MATCHES={'1144512','1216521','1187014','1144528','516204','366627','249224',
              '1136581','1136607'}
VALIDATION={'b61a3e1a','a4cc73aa','7dc35884'}
def shortlist():
    joins=json.loads((SCAN/'joins.json').read_text())
    members=json.loads((SCAN/'members.json').read_text())
    reserved=[v for k,vs in joins.items() if k.startswith('test_') for v in vs
              if len(vs)==1 or v['match'] in TEST_MATCHES]
    sessions=TEST_MATCHES|{v['match'] for v in reserved}
    players={v['player_id'] for v in reserved}
    grouped=defaultdict(list)
    used,hashes=_collect_used(Path('data'))
    for path in Path('data').glob('*/sources_provenance.json'):
        if path.parent==ROOT:continue
        for obj in json.loads(path.read_text(encoding='utf8')):
            used.add(obj.get('archive_member'))
    test=list(csv.DictReader(open('data/analysis_testset/manifest.csv')))
    hashes.update(row['sha256'] for row in test)
    used.update(row['archive_member'] for row in test)
    for key,vs in joins.items():
        if len(vs)!=1 or not key.startswith('candidates_'):continue
        v=vs[0]
        i=int(key.split('_')[1])
        # Same deliveries as pilot HF_0004 and HF_0023, re-encoded in the train archive.
        if i in {8,126}:continue
        member=members[i]
        if v['match'] in sessions or v['player_id'] in players or member in used:continue
        if '/train/' not in member:raise ValueError(member)
        group=Path(member).parent.name
        grouped[v['player']].append(dict(v,index=i,archive_member=member,source_class=group,
            shot_type=HF_SHOT_MAP[group],split='validation' if v['player_id'] in VALIDATION else 'train'))
    return [row for name,rows in sorted(grouped.items()) if len({r['shot_type'] for r in rows})>1
                for row in sorted(rows,key=lambda v:v['index'])],hashes

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    rows,hashes=shortlist()
    cutoffs=json.loads(Path(__file__).with_name("batter_cutoffs.json").read_text(encoding="utf-8-sig"))
    seen=set()
    sides={'train':[],'validation':[]}
    for r in rows:
        i=r['index']
        delivery=r['match'],r['innings'],r['over'],r['ball']
        if delivery in seen:raise ValueError(delivery)
        seen.add(delivery)
        src=SCAN/f'{i}.avi'
        aid=f"BS_{i:04d}"
        r.pop('player')
        dst=ROOT/r['split']/('CS_'+r['player_id'])/(aid+'.mp4')
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():_transcode_to_mp4(src,dst)
        r.update(action_id=aid,source_sha256=digest_file(src),sha256=digest_file(dst),
                 video=dst.relative_to(ROOT).as_posix())
        if hashes.intersection({r['source_sha256'],r['sha256']}):raise ValueError('duplicate '+aid)
        hashes.update([r['source_sha256'],r['sha256']])
        fps=probe_video(dst)['fps']
        r['contact_ms']=cutoffs[str(i)]*1000/fps
        a=ingest_action(action_id=aid,player_id='CS_'+r['player_id'],session_id='CS_'+r['match'],contact_ms=r['contact_ms'],
            side_video=dst,handedness='unknown',skill_band='professional',consent_status='restricted',
            shot_type=r['shot_type'],base_dir=ROOT,uncertainty_ms=0)
        event=a.events['bat_ball_contact']
        event.visibility=Visibility.PARTIAL
        event.annotator_id='offline_visual_estimate'
        event.uncertainty_ms=3000/fps
        a.player.permitted_use=['training'] if r['split']=='train' else ['evaluation']
        a.review_status=ReviewStatus.PENDING
        a.split=r['split']
        a.synchronization.verified=False
        a.labels.outcome=OutcomeLabel(runs=r['runs'],wicket=r['out'],scorer_verified=True,
            outcome_class='wicket' if r['out'] else {0:'dot',1:'1_3',2:'1_3',3:'1_3',4:'four',6:'six'}.get(r['runs'],'other_unknown'))
        a.notes=f"Source https://huggingface.co/datasets/rokmr/cricket-shot (listed Apache-2.0, local research only). Score strip matched to Cricsheet https://cricsheet.org/ (ODC-By) match {r['match']} over {r['over']}. No contact quality label."
        sides[r['split']].append(a)
        print(i,r['player_id'],r['shot_type'],r['runs'],flush=True)
    checks=assert_player_disjoint_splits(dict(sides,test=read_actions('data/cricket_clips/manual_test.jsonl')))
    write_json(ROOT/'checks.json',checks)
    for split,actions in sides.items():write_actions(ROOT/(split+'.jsonl'),actions)
    write_json(ROOT/'index.json',rows)
    with (ROOT/'index.csv').open('w',newline='',encoding='utf8') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
if __name__=='__main__':main()
