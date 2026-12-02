import json,sys,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from swe_study.audit import Run
from swe_study.common import write_json
with Run('zero_score_episode_trace') as run:
    (run.path/'driver.py').write_text(Path(__file__).read_text())
    summary=json.loads((ROOT/'results/local_full_behavior_audit/20261129T235937-6a0a3dac/validation.json').read_text())
    report=[]
    for episode in summary['episodes']:
        path=next((ROOT/episode['agent_run']/'openhands').rglob('output.jsonl'))
        raw=json.loads(path.read_text().splitlines()[0]);history=raw['history'];events=[]
        for index,event in enumerate(history):
            if event.get('action') in ('run','run_ipython','finish','message'):
                events.append({'index':index,'kind':event.get('action'),'args':event.get('args'),
                               'following_observation':history[index+1].get('content') if index+1<len(history) else None})
        report.append({'task':episode['task'],'condition':episode['condition'],'resolved':episode['resolved'],
                       'patch_chars':episode['patch_characters'],'agent_error':episode['agent_error'],'events':events})
    write_json(run.path/'traces.json',report)
    for entry in report:
        print('\n===',entry['task'],entry['condition'],'===')
        events=entry['events'];selected=events[:5]+([{'kind':'...'}] if len(events)>8 else [])+events[5 if len(events)<=8 else -3:]
        for e in selected:
            print(e['kind'],str(e.get('args',''))[:1300])
            if e.get('following_observation'):print('OBS',str(e['following_observation'])[:300])
