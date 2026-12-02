#!/bin/bash
set -uxo pipefail
source /opt/miniconda3/bin/activate
conda activate testbed || exit 1
cd /testbed || exit 1
cat > test_study_container_datetime.py <<'PY'
from marshmallow import Schema, fields

def test_list():
    class Example(Schema):
        values = fields.List(fields.DateTime())
    assert Example().fields['values'].inner.format is not None

def test_tuple():
    class Example(Schema):
        values = fields.Tuple((fields.DateTime(),))
    assert Example().fields['values'].tuple_fields[0].format is not None

PY
: '>>>>> Start Test Output'
python -m pytest -rA test_study_container_datetime.py
SWEBENCH_TEST_EXIT_CODE=$?
: '>>>>> End Test Output'
echo ">>>>> Test Exit Code: $SWEBENCH_TEST_EXIT_CODE"
