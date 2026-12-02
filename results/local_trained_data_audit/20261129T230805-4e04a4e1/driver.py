import json,re,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from swe_study.audit import Run,versions
from swe_study.common import sha256_file,write_json
from swe_study.data import text_content

with Run('local_trained_data_audit') as run:
    (run.path/'driver.py').write_text(Path(__file__).read_text())
    exp=json.loads((ROOT/'checkpoints/cloud/qwen-1.5b-32k-61871419/experiment.json').read_text())
    path=ROOT/exp['config']['train_file']
    actual=sha256_file(path);matches=actual==exp['train_source_sha256']
    report={'local_train_sha256':actual,'recorded_train_sha256':exp['train_source_sha256'],
            'matches_actual_nersc_training_source':matches,'local_runtime_versions':versions(),
            'trained_versions':exp['versions'],'optimizer_steps':exp['global_step'],
            'recorded_training_examples':exp['train_examples'],'recorded_validation_examples':exp['validation_examples']}
    if matches:
        functions=Counter();commands=Counter();roles=Counter();rows=0;edit_rows=0;assistant_messages=0
        with path.open() as stream:
            for line in stream:
                row=json.loads(line);rows+=1;has_edit=False
                for message in row['messages']:
                    roles[message['role']]+=1
                    if message['role']!='assistant':continue
                    assistant_messages+=1;content=text_content(message.get('content'))
                    for name,body in re.findall(r'<function=([A-Za-z0-9_]+)>(.*?)</function>',content,re.S):
                        functions[name]+=1
                        if name=='str_replace_editor':
                            for command in re.findall(r'<parameter=command>(.*?)</parameter>',body,re.S):
                                command=command.strip();commands[command]+=1
                                has_edit|=command in ('create','str_replace','insert')
                edit_rows+=has_edit
        report.update(source_examples=rows,assistant_messages=assistant_messages,roles=dict(roles),
                      matched_xml_functions=dict(functions),matched_xml_editor_commands=dict(commands),
                      examples_with_xml_editor_edits=edit_rows,
                      limitation='Counts cover the full source file before context eligibility filtering; successful tool selection and task resolution are not implied')
    write_json(run.path/'validation.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('trained_versions','local_runtime_versions')},indent=2))
