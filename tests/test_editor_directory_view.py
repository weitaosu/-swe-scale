"""Exercise the installed pinned editor against real Linux directory symlinks."""
import importlib.metadata
import sys
from pathlib import Path

import pytest

from swe_study.runtime import EDITOR_DIRECTORY_VIEW_BOOTSTRAP


@pytest.fixture
def editor(monkeypatch):
    # The training environment runs protocol tests; the separate agent environment
    # owns this pinned pure-Python editor. No simulated editor is substituted.
    root=Path(__file__).resolve().parents[1]
    package=root/'.envs/agent/lib/python3.12/site-packages'
    if package.is_dir():monkeypatch.syspath_prepend(str(package))
    import openhands_aci.editor.editor as module
    if importlib.metadata.version('openhands-aci')!='0.1.0':
        pytest.fail('The regression requires the recorded openhands-aci==0.1.0')
    original=module.OHEditor.view
    yield module
    module.OHEditor.view=original
    if hasattr(module.OHEditor,'_swe_study_directory_view'):
        del module.OHEditor._swe_study_directory_view


def test_real_editor_reproduces_empty_workspace_and_fix_lists_files(editor,tmp_path,monkeypatch):
    target=tmp_path/'testbed';target.mkdir()
    (target/'source.py').write_text('before\n')
    nested=target/'package';nested.mkdir();(nested/'module.py').write_text('pass\n')
    (target/'.hidden').write_text('hidden\n')
    outside=tmp_path/'outside';outside.mkdir();(outside/'do_not_follow.py').write_text('outside\n')
    (target/'nested_link').symlink_to(outside,target_is_directory=True)
    alias=tmp_path/"workspace with space's";alias.symlink_to(target,target_is_directory=True)
    tool=editor.OHEditor()
    # Quoted paths are an additional property of the corrected command. Reproduce
    # the original root-only behavior with a plain path the old shell accepts.
    plain_alias=tmp_path/'workspace';plain_alias.symlink_to(target,target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    alias=Path(alias.name)
    before=tool.view(Path('workspace'))
    assert 'source.py' not in before.output and 'workspace' in before.output
    scope={};exec(EDITOR_DIRECTORY_VIEW_BOOTSTRAP,scope)
    installed=editor.OHEditor.view
    exec(EDITOR_DIRECTORY_VIEW_BOOTSTRAP,scope)
    assert editor.OHEditor.view is installed
    result=tool.view(alias)
    assert not result.error
    assert str(alias/'source.py') in result.output
    assert str(alias/'package/module.py') in result.output
    assert '.hidden' not in result.output
    assert 'do_not_follow.py' not in result.output
    assert (target/'source.py').read_text()=='before\n'
    # Actual editing/history and error validation still use the original methods.
    tool.str_replace(alias/'source.py','before','after')
    assert (target/'source.py').read_text()=='after\n'
    tool.undo_edit(alias/'source.py')
    assert (target/'source.py').read_text()=='before\n'
    with pytest.raises(editor.EditorToolParameterInvalidError):tool.view(alias,[0,20])
    assert 'before' in tool.view(alias/'source.py').output
    assert 'source.py' in tool.view(Path('testbed')).output


def test_overlay_rejects_unexpected_editor_version(editor,monkeypatch):
    monkeypatch.setattr(importlib.metadata,'version',lambda name:'unexpected')
    original=editor.OHEditor.view
    with pytest.raises(RuntimeError,match='Unexpected editor version'):
        exec(EDITOR_DIRECTORY_VIEW_BOOTSTRAP,{})
    assert editor.OHEditor.view is original


def test_runtime_bootstraps_once_without_rewriting_agent_actions(tmp_path,monkeypatch):
    from types import ModuleType
    import swe_study.runtime as overlay
    actions=ModuleType('openhands.events.action')
    class IPythonRunCellAction:
        def __init__(self,code,include_extra=True):self.code=code
    actions.IPythonRunCellAction=IPythonRunCellAction
    monkeypatch.setitem(sys.modules,'openhands.events.action',actions)
    class IPythonRunCellObservation:
        content='SWE_STUDY_DIRECTORY_VIEW_READY'
    class Runtime:
        def __init__(self):self.calls=[]
        def run_action(self,action):self.calls.append(action);return IPythonRunCellObservation()
    overlay.configure_editor_directory_views(Runtime,tmp_path)
    runtime=Runtime();action=IPythonRunCellAction('print(file_editor(command="view",path="/workspace/repo"))')
    code=action.code
    runtime.run_action(action);runtime.run_action(action)
    assert len(runtime.calls)==3 and runtime.calls[0].code==EDITOR_DIRECTORY_VIEW_BOOTSTRAP
    assert runtime.calls[1] is action and runtime.calls[2] is action and action.code==code
    assert (tmp_path/'editor_directory_overlay.json').exists()
    # A new container/kernel needs its own bootstrap.
    other=Runtime();other.run_action(action);assert len(other.calls)==2


def test_failed_runtime_bootstrap_never_executes_agent_action(tmp_path,monkeypatch):
    from types import ModuleType,SimpleNamespace
    import swe_study.runtime as overlay
    actions=ModuleType('openhands.events.action')
    class IPythonRunCellAction:
        def __init__(self,code,include_extra=True):self.code=code
    actions.IPythonRunCellAction=IPythonRunCellAction
    monkeypatch.setitem(sys.modules,'openhands.events.action',actions)
    class Runtime:
        def __init__(self):self.calls=[]
        def run_action(self,action):
            self.calls.append(action)
            return SimpleNamespace(content='Traceback: incompatible editor')
    overlay.configure_editor_directory_views(Runtime,tmp_path)
    runtime=Runtime();action=IPythonRunCellAction('agent action')
    with pytest.raises(RuntimeError,match='directory overlay failed'):runtime.run_action(action)
    assert len(runtime.calls)==1 and runtime.calls[0] is not action
    assert not getattr(runtime,'_swe_study_directory_view_ready',False)
    assert not (tmp_path/'editor_directory_overlay.json').exists()
