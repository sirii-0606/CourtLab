import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from cricketlab.batting import compare_history, impact_evidence, player_forecast, shot_call


class BattingTests(unittest.TestCase):
    def test_ambiguous(self):
        self.assertIsNone(shot_call({'cut':.293,'cover_drive':.28,'other':.26,'pull':.167}))
        self.assertIsNone(shot_call({'cut':.52,'cover_drive':.48}))
        self.assertEqual(shot_call({'cut':.22,'cover_drive':.78}),'cover_drive')

    def test_contact_track(self):
        frames = [dict(timestamp_ms=i*40,side=dict(batter_bbox_xyxy=[10,10,50,110],
                  bat=dict(state='detected',bbox_xyxy=[50,70,60,90],confidence=.8),
                  ball=dict(state='detected',confidence=.7,center_px=[x,80])))
                  for i,x in enumerate([20,35,50,34,18])]
        self.assertEqual(impact_evidence(frames,80)['status'],'possible_contact')
        frames[3]['side']['ball']['state']='lost'
        self.assertEqual(impact_evidence(frames,80)['status'],'unresolved')

    def test_history(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            meta = dict(player_id='a',has_side=True,handedness='unknown',video_hashes=['current'],status='complete')
            tel = dict(frames=[dict(timestamp_ms=i,side=dict(pose=dict(valid=True,stride_span=i))) for i in range(6)],
                       contact_ms=5,headline_prediction=dict(status='prediction_available'))
            for i,h in enumerate(['first','second','third','first','current','different']):
                path = root/str(i)
                path.mkdir()
                (path/'job.json').write_text(json.dumps(dict(meta,video_hashes=[h],player_id='b' if i==5 else 'a')))
                (path/'telemetry.json').write_text(json.dumps(tel))
            result = compare_history(root,meta,tel)
            self.assertEqual(result['count'],3)
            self.assertEqual(result['metrics']['stride_span']['usual'],2)
            self.assertIsNone(compare_history(root,dict(meta,player_id='P_UPLOAD'),tel))

    def test_player_matches(self):
        a = SimpleNamespace(split='unassigned',player=SimpleNamespace(player_id='P'),action_id='query',
                            session_id='now', cameras={'side':SimpleNamespace(sha256='query')})
        refs = [dict(reviewed=True,player_id='P',action_id=str(i),session_id='old',
                     camera_sha256={'side':str(i)},technique_label='good',contact_label='edge') for i in range(5)]
        result = player_forecast(a,refs,[.99]*5,.1)
        self.assertEqual(result['result'],'good')
        self.assertEqual(result['clean_count'],0)
        refs[0]['reviewed']=False
        self.assertIsNone(player_forecast(a,refs,[.99]*5,.1))
        a.split = 'test'
        refs[0]['reviewed']=True
        self.assertIsNone(player_forecast(a,refs,[.99]*5,.1))
