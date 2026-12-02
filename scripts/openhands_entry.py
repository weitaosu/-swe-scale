#!/usr/bin/env python
"""Narrow local-data adapter around the pinned SWE-Gym OpenHands evaluator.
No project directory is mounted into the agent container. This wrapper must be
validated against the pinned checkout and official grader before benchmark use.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
from swe_study.common import setup_environment,read_json
setup_environment()
parser=argparse.ArgumentParser()
parser.add_argument("--tasks",required=True);parser.add_argument("--output",required=True);parser.add_argument("--run-id",required=True);parser.add_argument("--llm-config-file",required=True)
parser.add_argument("--max-steps",type=int,default=30);parser.add_argument("--timeout",type=int,default=1800)
args=parser.parse_args()
args.tasks=str(Path(args.tasks).resolve())
args.output=str(Path(args.output).resolve())
args.llm_config_file=str(Path(args.llm_config_file).resolve())
vendor=root/"vendor/SWE-Gym-OpenHands"
pinned=read_json("manifests/source_repositories.json")["repositories"]["SWE-Gym-OpenHands"]
head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=vendor,text=True).strip()
if head!=pinned["commit"]:raise ValueError("OpenHands checkout differs from its pinned revision")
subprocess.run(["git","diff","--quiet","HEAD"],cwd=vendor,check=True)
sys.path.insert(0,str(vendor));os.chdir(vendor)
os.environ.update(USE_HINT_TEXT="false",USE_INSTANCE_IMAGE="true",RUN_WITH_BROWSING="false")
# OpenHands owns the single-attempt policy; disable the nested SDK retry layer.
import openai
original_openai_init=openai.OpenAI.__init__
def single_attempt_openai(self,*pos,**kw):
    kw['max_retries']=0
    original_openai_init(self,*pos,**kw)
openai.OpenAI.__init__=single_attempt_openai
rows=[json.loads(line) for line in Path(args.tasks).read_text(encoding="utf-8").splitlines() if line.strip()]
from swe_study.evaluation import public_instance
if any(r != public_instance(r) for r in rows): raise ValueError("Expected public agent task fields only")
from swe_study.runtime import configure_runtime,configure_task_images
from owned_runtime_entry import restrict_cleanup
from openhands.runtime.impl.eventstream import eventstream_runtime
restrict_cleanup(eventstream_runtime,args.run_id)
configure_runtime(args.output)
configure_task_images(rows,args.output,args.run_id)
from evaluation.swe_bench import run_infer
import evaluation.utils.shared as shared
from openhands.llm import fn_call_converter
from swe_study.agent_protocol import configure_editor_arguments, configure_evaluator

with open(args.llm_config_file, 'rb') as handle:
    agent_settings=tomllib.load(handle).get('agent', {})
configure_editor_arguments(fn_call_converter)
configure_evaluator(run_infer, use_microagents=agent_settings.get('use_microagents', True),
                    output_dir=args.output)
original_instance=shared._process_instance_wrapper

def bounded_instance(*pos,**kw):
    kw["timeout_seconds"]=args.timeout
    kw["max_retries"]=0
    try: return original_instance(*pos,**kw)
    except Exception as exc:
        row=kw.get("instance",pos[1] if len(pos)>1 else None)
        return shared.EvalOutput(instance_id=row.instance_id,test_result={"git_patch":""},error=type(exc).__name__+": "+str(exc))
shared._process_instance_wrapper=bounded_instance

# Use the pinned evaluator functions with the public local rows. Its CLI creates
# new module globals which would bypass our per-episode configuration and checks.
import pandas as pd
llm=run_infer.get_llm_config_arg('llm.cs6158', args.llm_config_file)
if llm is None:
    raise ValueError('No [llm.cs6158] in the episode configuration')
llm.log_completions=True
metadata=shared.make_metadata(llm, 'cs6158-local-development-dev', 'CodeActAgent',
                              args.max_steps, 'cs6158-local', args.output, details=agent_settings)
output_file=str(Path(metadata.eval_output_dir)/'output.jsonl')
dataset=run_infer.filter_dataset(pd.DataFrame(rows), 'instance_id')
instances=shared.prepare_dataset(dataset, output_file, len(rows))
shared.run_evaluation(instances, metadata, output_file, 1, run_infer.process_instance,
                      timeout_seconds=args.timeout, max_retries=0)
