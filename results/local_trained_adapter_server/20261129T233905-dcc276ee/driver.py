from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from swe_study.audit import Run
from swe_study.common import assert_local_port_available
from swe_study.serving import serve

with Run('local_trained_adapter_server',{'model':'models/Qwen2.5-Coder-1.5B-Instruct',
         'adapter':'checkpoints/cloud/qwen-1.5b-32k-61871419','context_policy':'history-window-v2',
         'max_context':8192,'max_new_tokens':2048,'task_token_budget':32768}) as run:
    (run.path/'driver.py').write_text(Path(__file__).read_text())
    assert_local_port_available(8615)
    serve(run,'models/Qwen2.5-Coder-1.5B-Instruct','checkpoints/cloud/qwen-1.5b-32k-61871419',
          port=8615,max_context=8192,max_new_tokens=2048,paired=True,
          task_file='results/benchmark_local_15b_context_v2/development/task_budgets.jsonl',
          budget_ledger_dir='results/benchmark_local_15b_context_v2/development/token_ledgers',
          context_policy='history-window-v2')
