#!/usr/bin/env python3
"""CPU-only runtime construction and tool-mechanics check for one frozen task."""
import argparse
import asyncio
import json
from pathlib import Path
import re
import shlex
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'vendor/SWE-Gym-OpenHands'))
from swe_study.audit import Run
from swe_study.common import read_json,setup_environment,write_json


def control_action(run,runtime,action):
    action.timeout=60
    if hasattr(action,'blocking'): action.blocking=True
    observation=runtime.run_action(action)
    record={'action':type(action).__name__,'command':getattr(action,'command',None),
            'observation':type(observation).__name__,'content':getattr(observation,'content',''),
            'exit_code':getattr(observation,'exit_code',None)}
    run.event('runtime_control_action',**record)
    return observation,record


CHECKOUT_PROBE = r"""
import hashlib
import json
import subprocess
import sys

repository, base = sys.argv[1:]
git = ['git', '-c', 'safe.directory=' + repository,
       '-c', 'core.fileMode=false', '-C', repository]

def output(*args):
    return subprocess.check_output(git + list(args))

head = output('rev-parse', 'HEAD').decode().strip()
output('cat-file', '-e', base + '^{commit}')
report = {'head': head, 'expected_base_commit': base,
          'permission_only_differences': {}, 'permission_diff_sha256': {}}
for label, selector in [('HEAD', [base, 'HEAD']), ('index', ['--cached', base])]:
    raw = output('diff', '--raw', '--no-abbrev', '-z', '--no-renames',
                 '--no-ext-diff', '--no-textconv', '--ignore-submodules=none',
                 *selector, '--')
    fields = raw.split(b'\0')
    if fields[-1] != b'' or (len(fields) - 1) % 2:
        raise SystemExit('Malformed Git checkout diff')
    count = 0
    for index in range(0, len(fields) - 1, 2):
        header, path = fields[index:index + 2]
        modes = header.split()
        if (len(modes) != 5 or modes[0] not in (b':100644', b':100755')
                or modes[1] not in (b'100644', b'100755')
                or modes[0][1:] == modes[1] or modes[2] != modes[3]
                or modes[4] != b'M'):
            raise SystemExit(label + ' differs in tracked contents, paths or file types: '
                             + repr(path))
        count += 1
    report['permission_only_differences'][label] = count
    report['permission_diff_sha256'][label] = hashlib.sha256(raw).hexdigest()
# Compare the live working tree with its already-validated index. core.fileMode
# affects filesystem permission changes; committed/index modes were checked above.
subprocess.run(git + ['diff', '--exit-code', '--no-ext-diff', '--no-textconv',
                     '--ignore-submodules=none', '--'], check=True)
print(json.dumps(report, sort_keys=True))
print('SWE_STUDY_CHECKOUT_OK')
"""


def checkout_command(base_commit,repository='/testbed'):
    if not re.fullmatch('[0-9a-f]{40}',base_commit): raise ValueError('Expected the frozen full Git base commit')
    # Historical task Dockerfiles chmod tracked files before their setup commit.
    # Permit only regular-file executable-bit changes with identical blob IDs.
    return ('python3 -c '+shlex.quote(CHECKOUT_PROBE)+' '+
            shlex.quote(str(repository))+' '+shlex.quote(base_commit))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-file',required=True)
    args=parser.parse_args();setup_environment()
    rows=json.loads(Path(args.task_file).read_text())
    if len(rows)!=1 or any(rows[0].get(key) for key in ('patch','test_patch','hints_text')):
        raise ValueError('Runtime preparation requires one public task with no reference patch')
    with Run('benchmark_runtime_prepare',vars(args)) as run:
        from swe_study.runtime import configure_runtime,configure_task_images
        from swe_study.docker_storage import require_storage
        from swe_study.storage import StorageGuard
        configure_runtime(run.path);configure_task_images(rows,run.path,run.id)
        require_storage();StorageGuard().check(8*10**9)
        import yaml
        from openhands.core.config import AppConfig,SandboxConfig
        from openhands.events import EventStream
        from openhands.storage.memory import InMemoryFileStore
        from openhands.runtime.impl.eventstream.eventstream_runtime import EventStreamRuntime
        from openhands.agenthub.codeact_agent.codeact_agent import CodeActAgent
        from openhands.events.action import CmdRunAction,IPythonRunCellAction
        task=yaml.safe_load((ROOT/'vendor/swe-bench-tasks/tasks'/rows[0]['instance_id']/'task.yaml').read_text())
        repairs=read_json('manifests/image_overrides.json')['overrides']
        image=repairs.get(rows[0]['instance_id'],{}).get('image',task['image'])
        cfg=AppConfig(run_as_openhands=False,workspace_base=None,workspace_mount_path=None,
                      file_store='memory',cache_dir=str(ROOT/'.cache/openhands'),
                      sandbox=SandboxConfig(base_container_image=image,use_host_network=False,
                                            keep_runtime_alive=False,timeout=60,platform='linux/amd64'))
        runtime=EventStreamRuntime(cfg,EventStream(run.id,InMemoryFileStore()),sid='cs6158-'+run.id,
                                    plugins=CodeActAgent.sandbox_plugins)
        try:
            asyncio.run(runtime.connect());runtime.container.reload()
            details=runtime.container.attrs
            if details.get('Mounts') or details['HostConfig'].get('Privileged'):
                raise ValueError('Runtime unexpectedly exposes a host mount or privilege')
            for bindings in details['HostConfig'].get('PortBindings',{}).values():
                if any(b.get('HostIp')!='127.0.0.1' for b in bindings): raise ValueError('Runtime port is not loopback-only')
            # This executes the agent's command tool, independently of model quality.
            action=CmdRunAction(command=checkout_command(rows[0]['base_commit']),blocking=True,keep_prompt=False)
            observation,checkout=control_action(run,runtime,action)
            write_json(run.path/'checkout.json',{**checkout,'expected_base_commit':rows[0]['base_commit']})
            if getattr(observation,'exit_code',None)!=0 or 'SWE_STUDY_CHECKOUT_OK' not in observation.content:
                print(json.dumps(checkout,indent=2))
                raise ValueError('Runtime task checkout/command execution failed; inspect '+str(run.path/'checkout.json'))
            # The agent-facing workspace is a symlink. A file-only probe under
            # /testbed cannot catch an editor that reports that directory empty.
            listing_alias='/tmp/swe_study_directory_'+run.id
            listing_code=('from pathlib import Path; '
                          'Path('+repr(listing_alias)+').symlink_to("/testbed", target_is_directory=True)')
            observation,record=control_action(run,runtime,CmdRunAction(command='python -c '+shlex.quote(listing_code)))
            if getattr(observation,'exit_code',None)!=0:
                raise ValueError('Runtime directory-view fixture failed')
            observation,record=control_action(run,runtime,IPythonRunCellAction(
                code='print(file_editor(command="view", path='+repr(listing_alias)+'))',include_extra=False))
            write_json(run.path/'workspace_directory_view.json',record)
            # The editor bounds long listings. Require a real descendant line,
            # rather than a sentinel which could fall beyond that output limit.
            if (not any(line.startswith(listing_alias+'/') for line in observation.content.splitlines())
                    or 'ERROR:' in observation.content):
                raise ValueError('Runtime editor cannot list the symlinked workspace; inspect workspace_directory_view.json')
            marker='/testbed/.swe_study_probe_'+run.id.replace('-','_')
            actions=[IPythonRunCellAction(code='print(file_editor(command="create", path='+repr(marker)+', file_text="before\\n"))'),
                     IPythonRunCellAction(code='print(file_editor(command="view", path='+repr(marker)+'))'),
                     IPythonRunCellAction(code='print(file_editor(command="str_replace", path='+repr(marker)+', old_str="before", new_str="after"))'),
                     CmdRunAction(command='python -c '+json.dumps('from pathlib import Path; assert Path('+repr(marker)+').read_text()=="after\\n"')),
                     CmdRunAction(command='git -C /testbed add -- '+marker),
                     CmdRunAction(command='git -C /testbed diff --cached -- '+marker)]
            for action in actions:
                observation,record=control_action(run,runtime,action)
                if getattr(observation,'exit_code',None) not in (None,0) or 'Error' in type(observation).__name__:
                    print(json.dumps(record,indent=2))
                    raise ValueError('Runtime view/edit/test control failed')
            if '+after' not in observation.content: raise ValueError('Runtime patch export failed')
            write_json(run.path/'runtime.json',{'passed':True,'instance_id':rows[0]['instance_id'],
                         'base_image':image,'runtime_image':details['Config']['Image'],
                         'runtime_image_id':details['Image'],'tool_execution':'view/edit/test/patch passed',
                         'workspace_directory_view':'starting-symlink listing passed',
                         'checkout_validation':'Tracked contents, paths and file types match frozen base; regular-file executable-bit differences are counted and hashed in checkout.json'})
        finally:
            if runtime.container is not None:
                try:
                    (run.path/'container.stdout.log').write_bytes(runtime.container.logs(stdout=True,stderr=False))
                    (run.path/'container.stderr.log').write_bytes(runtime.container.logs(stdout=False,stderr=True))
                    runtime.container.reload();write_json(run.path/'container_final_state.json',runtime.container.attrs['State'])
                except Exception as exc: run.event('container_log_error',error=str(exc))
                runtime.close(rm_all_containers=False)


if __name__=='__main__':main()
