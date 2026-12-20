"""Join first-frame score strips to Cricsheet delivery records. No labels inferred from names."""
from pathlib import Path
from collections import defaultdict,Counter
import zipfile,json
root=Path('runs/batter-scan')
def resolve(league,kinds=('candidates','test')):
    wanted=defaultdict(list)
    for kind in kinds:
        for line in Path(f'scripts/scoreboard_{kind}.txt').read_text(encoding='utf-8-sig').splitlines():
            if not line or line.startswith('#'):continue
            idx,score,w,over,name,runs,comp=line.split()
            if comp==league:wanted[int(score),int(w)].append((kind,idx,over,name.replace('_',' ').lower(),runs))
    matches=defaultdict(list)
    with zipfile.ZipFile(root/f'{league}.zip') as z:
        for fn in z.namelist():
            if not fn.endswith('.json'):continue
            obj=json.loads(z.read(fn))
            info=obj['info']
            if info['gender']!='male' or info['dates'][0]>'2021-01-31': continue
            totals=Counter()
            for inn_idx,inn in enumerate(obj['innings']):
                team=inn['team']
                sr=Counter()
                score=w=0
                for ov in inn['overs']:
                    legal=0
                    for j,ball in enumerate(ov['deliveries']):
                        batter=ball['batter']
                        if (score,w) in wanted:
                            mark=str(ov['over'])+'.'+str(legal)
                            for kind,idx,over,name,runs in wanted[score,w]:
                                if name!='*' and name not in batter.lower():continue
                                if runs!='*' and int(runs)!=sr[batter]:continue
                                if over!='*' and float(over)!=float(mark):continue
                                if kind=='test' and idx in ('2','20','22','27','48','42') and team!={'2':'Australia','20':'England','22':'England','27':'Sri Lanka','48':'India','42':'India'}[idx]:continue
                                if kind=='test' and idx in ('2','20','22') and 2*totals[team]-sum(totals.values())+score!={'2':426,'20':121,'22':100}[idx]:continue
                                if kind=='test' and idx=='27' and sum(totals.values())-2*totals[team]!=506:continue
                                if kind=='test' and idx=='48' and totals['Australia']!=556:continue
                                if kind=='test' and idx=='42' and ('Pakistan' not in info['teams'] or mark!='11.1'):continue
                                matches[kind+'_'+idx].append(dict(player=batter,player_id=info['registry']['people'][batter],
                                   match=fn[:-5],date=info['dates'][0],team=team,teams=info['teams'],over=mark,ball=j,
                                   innings=inn_idx,score=score,wickets=w,batter_score=sr[batter],runs=ball['runs']['batter'],
                                   extra=ball['runs']['extras'],out=any(v['player_out']==batter for v in ball.get('wickets',[]))))
                        score+=ball['runs']['total']
                        sr[batter]+=ball['runs']['batter']
                        w+=sum(v['kind']!='retired hurt' for v in ball.get('wickets',[]))
                        if not {'wides','noballs'} & set(ball.get('extras',{})):legal+=1
                totals[team]+=score
    return matches
if __name__=='__main__':
    matches={}
    for name in ('ipl','bbl','psl','odis','tests','t20s'):
        matches.update(resolve(name))
        (root/'joins.json').write_text(json.dumps(matches,indent=1))
        print(name,len(matches),flush=True)
