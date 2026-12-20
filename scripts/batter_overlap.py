"""Cross-check recurring strikers in prior clips. Never use these records in the fit."""
import json
from pathlib import Path
from scripts.resolve_scoreboards import resolve

if __name__=="__main__":
    matches={}
    for league in ("ipl","psl","odis","t20s","tests"):
        matches.update(resolve(league,("previous",)))
    cohort=json.loads(Path("data/batter_cohort/index.json").read_text())
    audit=[]
    for key,values in matches.items():
        if len(values)!=1:
            continue
        v=values[0]
        actions=[r for r in cohort if r["player_id"]==v["player_id"]]
        if actions:
            repeated=[r["action_id"] for r in actions if all(v[k]==r[k] for k in ("match","innings","over","ball"))]
            audit.append(dict(source_row=key,player_id=v["player_id"],split=actions[0]["split"],
                              actions=len(actions),same_delivery=repeated))
    Path("artifacts/batter-refresh/prior_overlap.json").write_text(json.dumps(audit,indent=2))
