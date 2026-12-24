"""The nsys analyzers on small synthetic traces, including the ones they have to reject."""

import sqlite3

import pytest

from benchmarks.micro import analyze_paged_forward as forwards
from benchmarks.serving import analyze_decode_steps as steps

US = 1000


class Trace:
    """An nsys export with the columns the analyzers read. Times are in microseconds."""

    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE TABLE StringIds (id INTEGER, value TEXT)")
        for kind, columns in (("KERNEL", "start, end, correlationId, shortName, demangledName"),
                              ("GRAPH_TRACE", "start, end, correlationId"),
                              ("MEMSET", "start, end, correlationId"),
                              ("MEMCPY", "start, end, correlationId, copyKind, bytes"),
                              ("RUNTIME", "start, end, correlationId, nameId")):
            self.db.execute(f"CREATE TABLE CUPTI_ACTIVITY_KIND_{kind} ({columns})")
        self.names, self.calls = {}, 0

    def name(self, text):
        if text not in self.names:
            self.names[text] = len(self.names)
            self.db.execute("INSERT INTO StringIds VALUES (?, ?)", (self.names[text], text))
        return self.names[text]

    def add(self, kind, *values):
        marks = ", ".join("?" * len(values))
        self.db.execute(f"INSERT INTO CUPTI_ACTIVITY_KIND_{kind} VALUES ({marks})", values)

    def call(self, name, start, duration=5):
        self.calls += 1
        self.add("RUNTIME", start * US, (start + duration) * US, self.calls, self.name(name))
        return self.calls

    def kernel(self, name, start, end, call, full=None):
        full = full or f"void baryte::kernels::<unnamed>::{name}(int)"
        self.add("KERNEL", start * US, end * US, call, self.name(name), self.name(full))


def forward_trace(replayed, per_forward=5):
    t = Trace()
    for f in range(forwards.FORWARDS):
        call = t.call("cudaGraphLaunch_v10000", 10 * f) if replayed else None
        for k in range(per_forward):
            at = 1000 * f + 100 * k
            t.kernel("k", at, at + 90, call or t.call("cudaLaunchKernel_v7000", 10 * f + k, 1))
    return t


def test_forwards_from_graphs_and_kernel_by_kernel():
    eager, graph = (forwards.analyze(forward_trace(r).db) for r in (False, True))
    assert eager["kernels_per_forward"] == graph["kernels_per_forward"] == 5
    assert eager["launch_calls_per_forward"] == 5 and graph["launch_calls_per_forward"] == 1
    for report in eager, graph:
        assert not (report["host_waits"] or report["copies"] or report["device_allocations"]
                    or report["foreign_kernels"])


def test_forward_with_a_kernel_of_somebody_else():
    t = forward_trace(False)
    for f in range(forwards.FORWARDS):
        at = 1000 * f + 600
        t.kernel("Kernel2", at, at + 50, t.call("cudaLaunchKernel_v7000", 10 * f + 6, 1), "Kernel2")
    assert forwards.analyze(t.db)["foreign_kernels"] == {"Kernel2": 4}


def test_forward_with_waits_copies_or_missing_calls():
    t = forward_trace(True)
    t.call("cudaStreamSynchronize_v3020", 5)
    t.add("MEMCPY", 0, 1, t.call("cudaMemcpyAsync_v3020", 6), 2, 64)
    report = forwards.analyze(t.db)
    assert report["host_waits"] == 1 and report["copies"] == {"d2h": {"count": 1, "bytes": 64}}

    t = forward_trace(True)
    t.kernel("k", 9000, 9001, 999)  # from a call the trace does not have
    with pytest.raises(ValueError, match="launch calls"):
        forwards.analyze(t.db)
    t = forward_trace(True)
    t.kernel("k", 9000, 9001, 1)
    with pytest.raises(ValueError, match="not 4 forwards"):
        forwards.analyze(t.db)


def decode_trace(late_step=None, replayed=True, count=12):
    """Steps of 1,000 us. Each is launched while the one before it runs, except a late one."""
    t = Trace()
    shift = 0
    for i in range(count):
        begin = 1000 * i + shift
        launch = begin - 800
        if i == late_step:
            launch, shift = begin + 50, shift + 100
            begin += 100
        t.kernel("upload_kernel", begin, begin + 5, t.call("cudaLaunchKernel_v7000", launch))
        if replayed:
            t.add("GRAPH_TRACE", (begin + 8) * US, (begin + 960) * US, t.call("cudaGraphLaunch_v10000", launch + 6))
        else:
            for k in range(3):
                at = begin + 8 + 300 * k
                t.kernel("k", at, at + 290, t.call("cudaLaunchKernel_v7000", launch + 6 + k, 1))
        t.kernel("select_token_kernel", begin + 965, begin + 980, t.call("cudaLaunchKernel_v7000", launch + 12))
        t.call("cudaEventSynchronize_v3020", launch + 20, 100)
    return t


@pytest.mark.parametrize("replayed", [True, False])
def test_decode_steps_launched_ahead(replayed):
    report = steps.analyze(decode_trace(replayed=replayed).db)
    assert report["steps"] == 6 and report["from_graphs"] == (6 if replayed else 0)
    assert report["steps_that_waited_for_the_host"] == 0
    assert report["launched_ahead_ms_min"] == pytest.approx(0.78)
    assert report["launch_calls_per_step"] == (3 if replayed else 5)
    assert report["foreign_kernels"] == (None if replayed else {})
    assert report["host_waits_per_step"] == {"cudaEventSynchronize": pytest.approx(1, abs=0.2)}
    if replayed:
        assert report["between_forwards_us_p50"] == pytest.approx(48)
        assert report["device_idle_between_forwards_us_p50"] == pytest.approx(28)


def test_decode_step_that_waited_is_found():
    report = steps.analyze(decode_trace(late_step=6).db)
    assert report["steps_that_waited_for_the_host"] == 1
    assert report["launched_ahead_ms_min"] < 0


def test_decode_step_with_a_kernel_of_somebody_else():
    t = decode_trace(replayed=False)
    assert not steps.analyze(t.db)["foreign_kernels"]
    t.kernel("Kernel2", 4902, 4906, t.call("cudaLaunchKernel_v7000", 4210, 1), "Kernel2")
    assert steps.analyze(t.db)["foreign_kernels"] == {"Kernel2": 1}


def test_decode_trace_with_a_copy_to_the_host_or_without_steps():
    t = decode_trace()
    t.add("MEMCPY", 5970 * US, 5975 * US, t.call("cudaMemcpyAsync_v3020", 5200), 2, 64)
    assert steps.analyze(t.db)["copies_to_host"] == 1
    with pytest.raises(ValueError, match="run of decode steps"):
        steps.analyze(forward_trace(False).db)
