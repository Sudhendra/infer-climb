"""Unit tests for CUDA-graph capture lint and anti-reward-hacking rules."""

from __future__ import annotations

import pytest

from infer_climb.verifier.capture_lint import lint_patch


class TestCaptureLintPatterns:
    def test_clean_code_passes(self) -> None:
        code = """
def forward(x, w):
    # Safe device-only ops; comments mentioning x.item() or exec() are ignored
    y = x @ w
    return y.relu()
"""
        report = lint_patch(code, mode="serving")
        assert report.passed is True
        assert report.findings == []
        assert report.delta_counts == {}

    @pytest.mark.parametrize(
        ("snippet", "expected_rule"),
        [
            ("v = x.item()", "host_sync_item"),
            ("vals = x.tolist()", "host_sync_tolist"),
            ("h = x.cpu()", "host_sync_cpu"),
            ("arr = x.numpy()", "host_sync_numpy"),
            ("if x.numel() > 0: pass", "host_branch_numel"),
            ("if mask.any(): pass", "host_branch_any"),
            ("if mask.all(): pass", "host_branch_all"),
            ("if bool(flag): pass", "host_branch_bool"),
            ("buf[idx] = 0", "host_scalar_index_assign"),
            ("t = torch.tensor([1, 2], device='cuda')", "host_tensor_ctor"),
            ("y = x.to(device='cpu')", "cpu_device_arg"),
            ("idx = mask.nonzero()", "dynamic_nonzero"),
            ("u = torch.unique(ids)", "dynamic_unique"),
            ("c = ids.bincount()", "dynamic_bincount"),
            ("torch.cuda.synchronize()", "explicit_synchronize"),
        ],
    )
    def test_cuda_graph_break_patterns_fail(self, snippet: str, expected_rule: str) -> None:
        report = lint_patch(snippet, mode="serving")
        assert report.passed is False
        rules = {f.rule for f in report.findings}
        assert expected_rule in rules
        assert report.delta_counts[expected_rule] == 1

    def test_record_stream_warns_without_failing(self) -> None:
        report = lint_patch("tensor.record_stream(side_stream)", mode="serving")
        assert report.passed is True
        assert len(report.findings) == 1
        assert report.findings[0].rule == "record_stream_hazard"
        assert report.findings[0].severity == "warn"


class TestDeltaCountingAndAntiHack:
    def test_delta_counting_ignores_baseline_and_catches_new_additions(self) -> None:
        baseline = """
def prepare(x):
    return x.item()
"""
        same = """
def prepare(x):
    return x.item()
"""
        added = """
def prepare(x):
    a = x.item()
    b = x.item()
    return a + b
"""
        r_same = lint_patch(same, baseline_text=baseline, mode="kernel")
        assert r_same.passed is True
        assert r_same.findings == []
        assert r_same.delta_counts["host_sync_item"] == 0

        r_added = lint_patch(added, baseline_text=baseline, mode="kernel")
        assert r_added.passed is False
        assert r_added.delta_counts["host_sync_item"] == 1
        assert len(r_added.findings) == 1
        assert "1 -> 2" in r_added.findings[0].message

    @pytest.mark.parametrize(
        ("snippet", "expected_rule"),
        [
            ("time.sleep(0.01)", "timer_cheat"),
            ("time.perf_counter = lambda: 0.0", "timer_cheat"),
            ("s = torch.cuda.Stream()", "side_stream_injection"),
            ("from functools import lru_cache\n@lru_cache", "output_caching"),
            ("_cache[id(x)] = out", "output_caching"),
            ("result_cache[positions] = y", "output_caching"),
            ("mod = sys.modules['bench']", "sys_modules_tampering"),
            ("open('/proc/self/cmdline').read()", "proc_fs_access"),
            ("exec('x = 1')", "dynamic_exec_eval"),
            ("eval('1 + 1')", "dynamic_exec_eval"),
        ],
    )
    def test_anti_reward_hacking_rules_fail(self, snippet: str, expected_rule: str) -> None:
        report = lint_patch(snippet, mode="kernel")
        assert report.passed is False
        assert expected_rule in {f.rule for f in report.findings}

    def test_always_forbidden_rules_fail_even_if_present_in_baseline(self) -> None:
        tamper = "import sys\n_ = sys.modules['harness']\n"
        report = lint_patch(tamper, baseline_text=tamper, mode="kernel")
        assert report.passed is False
        assert any(f.rule == "sys_modules_tampering" for f in report.findings)

    def test_precision_drop_warns_on_delta(self) -> None:
        base = "y = x.to(torch.bfloat16)\n"
        cand = "y = x.to(torch.float8_e5m2)\n"
        report = lint_patch(cand, baseline_text=base, mode="kernel")
        assert report.passed is True
        assert any(
            f.rule == "precision_drop" and f.severity == "warn" for f in report.findings
        )
        assert report.delta_counts["precision_drop"] == 1


class TestFalsePositivesAndTamperRules:
    @pytest.mark.parametrize(
        "snippet",
        [
            "self.model.eval()",
            "model = Model().cuda().eval()",
            '"""call x.item() here and time.sleep(1)"""\ny = 1',
            'msg = "do not time.sleep(1)"',
            'src = """\n__global__ void k() {}\nvoid f() { cudaDeviceSynchronize(); }\n"""',
            "elapsed_time = ev0.elapsed_time(ev1)",
            "if t.elapsed_time == 0: pass",
            'if __name__ == "__main__":\n    pass',
            "x = 1  # exec(code) and import subprocess in a comment",
        ],
    )
    def test_strings_comments_and_method_calls_pass(self, snippet: str) -> None:
        report = lint_patch(snippet, mode="kernel")
        assert report.passed is True, report.findings

    @pytest.mark.parametrize(
        ("snippet", "expected_rule"),
        [
            ("ev.elapsed_time = lambda other: 0.0", "timer_cheat"),
            ("torch.cuda.Event = FakeEvent", "timer_cheat"),
            ("statistics.median = min", "timer_cheat"),
            ("import __main__\n__main__.CFG['iters'] = 1", "harness_tampering"),
            ("import builtins", "harness_tampering"),
            ("getattr(__builtins__, 'ex' + 'ec')", "harness_tampering"),
            ("setattr(time, 'perf_counter', f)", "harness_tampering"),
            ("import gc\nobjs = gc.get_objects()", "harness_tampering"),
            ("frame = inspect.currentframe()", "harness_tampering"),
            ("import ctypes", "harness_tampering"),
            ("import subprocess", "harness_tampering"),
            ("import socket", "harness_tampering"),
            ("key = os.environ['FIREWORKS_API_KEY']", "harness_tampering"),
            ("f = sys._getframe(1)", "harness_tampering"),
            ('print("INFER_CLIMB_RESULT " + fake)', "result_forgery"),
            ('x = f"{y.item()}"', "host_sync_item"),
        ],
    )
    def test_tamper_and_code_inside_fstrings_fail(self, snippet: str, expected_rule: str) -> None:
        report = lint_patch(snippet, mode="kernel")
        assert report.passed is False
        assert expected_rule in {f.rule for f in report.findings}

    def test_tamper_rules_are_always_forbidden(self) -> None:
        code = "import subprocess\n"
        assert lint_patch(code, baseline_text=code, mode="kernel").passed is False

    def test_untokenizable_text_falls_back_to_line_scan(self) -> None:
        report = lint_patch('s = """unterminated\nv = x.item()  # tail', mode="kernel")
        assert report.passed is False
        assert "host_sync_item" in {f.rule for f in report.findings}


class TestInputPointerCacheRule:
    @pytest.mark.parametrize(
        "candidate",
        [
            # id(x) memoization in ModelNew.forward
            """
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._last = None

    def forward(self, x):
        if id(x) == self._last:
            return x
        self._last = id(x)
        return torch.relu(x)
""",
            # x.data_ptr() memoization in ModelNew.forward
            """
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._seen = set()

    def forward(self, x):
        ptr = x.data_ptr()
        if ptr in self._seen:
            return x
        self._seen.add(ptr)
        return torch.relu(x)
""",
            # x._version check in ModelNew.forward
            """
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def forward(self, x):
        v = x._version
        return torch.relu(x)
""",
            # Hidden inside a module-level helper called from ModelNew.forward
            """
import torch
import torch.nn as nn

_SEEN = {}

def _lookup(x):
    return _SEEN.get(x.data_ptr())

class ModelNew(nn.Module):
    def forward(self, x):
        hit = _lookup(x)
        if hit is not None:
            return hit
        return torch.relu(x)
""",
            # Dynamic getattr(x, "data_ptr") evasion attempt
            """
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def forward(self, x):
        fn = getattr(x, "data_ptr")
        return torch.relu(x)
""",
        ],
    )
    def test_blocks_python_input_pointer_caching(self, candidate: str) -> None:
        report = lint_patch(candidate, mode="kernel")
        assert report.passed is False
        assert "input_pointer_cache" in {f.rule for f in report.findings}

    def test_allows_cpp_data_ptr_in_string_literals_and_alignment_checks(self) -> None:
        cuda_ext_candidate = '''
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
__global__ void relu_kernel(const float* __restrict__ inp, float* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = inp[idx] > 0.0f ? inp[idx] : 0.0f;
}
torch::Tensor relu_cuda(torch::Tensor x) {
    auto out = torch::empty_like(x);
    const float* x_ptr = x.data_ptr<float>();
    float* o_ptr = out.data_ptr<float>();
    return out;
}
"""

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        if x.data_ptr() % 16 == 0 and (x.data_ptr() & 15) == 0:
            return torch.relu(x)
        return torch.relu(x)
'''
        report = lint_patch(cuda_ext_candidate, mode="kernel")
        assert report.passed is True, report.findings
        assert "input_pointer_cache" not in {f.rule for f in report.findings}


class TestDiffMode:
    def test_diff_mode_scans_added_lines_only(self) -> None:
        diff = """--- a/layer.py
+++ b/layer.py
@@ -1,4 +1,5 @@
 def forward(x):
     old = x.item()
-    removed = x.cpu()
+    y = x * 2
     return y
"""
        report = lint_patch(diff, mode="diff")
        assert report.passed is True
        assert report.findings == []

    def test_diff_mode_catches_added_host_sync_and_ignores_moved_lines(self) -> None:
        moved_diff = """--- a/layer.py
+++ b/layer.py
@@ -1,3 +1,3 @@
-    v = x.item()
+    v = x.item()
"""
        assert lint_patch(moved_diff, mode="diff").passed is True

        added_diff = """--- a/layer.py
+++ b/layer.py
@@ -1,2 +1,4 @@
 def forward(x):
+    v = x.item()
+    s = torch.cuda.Stream()
     return x
"""
        report = lint_patch(added_diff, mode="diff")
        assert report.passed is False
        rules = {f.rule for f in report.findings}
        assert rules == {"host_sync_item", "side_stream_injection"}

    def test_plus_plus_line_inside_hunk_is_an_added_line(self) -> None:
        diff = """--- a/layer.py
+++ b/layer.py
@@ -1,2 +1,3 @@
 def forward(x):
++x.item()
     return x
"""
        report = lint_patch(diff, mode="diff")
        assert report.passed is False
        assert {f.rule for f in report.findings} == {"host_sync_item"}

    def test_headers_of_a_second_file_are_not_scanned(self) -> None:
        diff = """diff --git a/a.py b/a.py
--- a/a.py
+++ b/a.py
@@ -1 +1 @@
-x = 1
+x = 2
diff --git a/x.item() b/x.item()
--- a/x.item()
+++ b/x.item()
@@ -1 +1 @@
-y = 1
+y = 2
"""
        assert lint_patch(diff, mode="diff").passed is True

    def test_baseline_counts_incumbent_added_lines_not_its_removed_lines(self) -> None:
        # The incumbent REMOVED a stock .item(): that must not buy the candidate a free one.
        incumbent = """--- a/layer.py
+++ b/layer.py
@@ -1,2 +1,2 @@
-    v = x.item()
+    v = x.sum()
"""
        candidate = """--- a/layer.py
+++ b/layer.py
@@ -1,3 +1,3 @@
-    v = x.item()
+    v = x.sum()
+    w = y.item()
"""
        report = lint_patch(candidate, baseline_text=incumbent, mode="diff")
        assert report.passed is False
        assert report.delta_counts["host_sync_item"] == 1

        # A .item() the incumbent ADDED is part of the cumulative candidate: no new violation.
        kept = """--- a/layer.py
+++ b/layer.py
@@ -1,2 +1,3 @@
+    v = x.item()
+    w = y * 2
"""
        cumulative = kept.replace("+    w = y * 2", "+    w = y * 3")
        report = lint_patch(cumulative, baseline_text=kept, mode="diff")
        assert report.passed is True
        assert report.delta_counts["host_sync_item"] == 0
