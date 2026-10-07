"""CPU-only SQLite fixtures and pure host marker lifecycle tests."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module

analysis = load('hybrid_nsys_analysis','scripts/analyze_hybrid_nsys.py')
profile = load('hybrid_nsys_profile','benchmarks/hybrid_nsys.py')
PID = 11
GLOBAL_PID = PID << 24


def database(text_id=False):
    connection=sqlite3.connect(':memory:')
    connection.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,globalPid INTEGER,deviceId INTEGER,streamId INTEGER,correlationId INTEGER,shortName INTEGER)')
    if text_id:
        connection.execute('CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,globalTid INTEGER,textId INTEGER)')
        connection.execute('CREATE TABLE StringIds(id INTEGER,value TEXT)')
        connection.execute('INSERT INTO StringIds VALUES(1,?)',('LayerFerry CPU expert layer=0 expert=1',))
        connection.execute('INSERT INTO NVTX_EVENTS VALUES(100,200,?,1)',(GLOBAL_PID+1,))
    else:
        connection.execute('CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,globalTid INTEGER,text TEXT)')
        connection.execute('INSERT INTO NVTX_EVENTS VALUES(100,200,?,?)',(GLOBAL_PID+1,'LayerFerry CPU expert layer=0 expert=1'))
    return connection


def kernel(connection,start,end,pid=GLOBAL_PID,stream=1):
    connection.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,0,?,7,1)',(start,end,pid,stream))


def test_interval_union_and_intersection_do_not_double_count_concurrent_ranges():
    left=analysis.merge_intervals([(100,200),(130,170),(190,250),(400,410)])
    right=analysis.merge_intervals([(150,230),(160,260),(410,450)])
    assert left==[(100,250),(400,410)]
    assert right==[(150,260),(410,450)]
    assert analysis.intersection_intervals(left,right)==[(150,250)]


@pytest.mark.parametrize('text_id',[False,True])
def test_real_device_kernel_intersection_and_same_process_ids(text_id):
    connection=database(text_id)
    kernel(connection,150,250)
    kernel(connection,180,260,stream=2)
    kernel(connection,100,200,pid=12<<24)
    result=analysis.analyze(connection)
    assert result['evidence_available'] and result['overlap_measured'] and result['overlap_observed']
    assert result['cpu_union_ns']==100 and result['gpu_compute_union_ns']==110
    assert result['intersection_union_ns']==50 and result['cpu_overlap_fraction']==0.5
    assert result['device_kernel_count']==2 and result['all_device_kernel_rows']==3
    assert result['samples'][0]['cpu_global_tid']==GLOBAL_PID+1
    assert result['samples'][0]['kernel_global_pid']==GLOBAL_PID
    connection.close()


def test_host_annotations_and_cuda_api_or_copies_never_substitute_for_device_kernels():
    connection=database()
    connection.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER,end INTEGER,globalPid INTEGER)')
    connection.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,globalTid INTEGER)')
    connection.execute('INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(100,200,?)',(GLOBAL_PID,))
    connection.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(100,200,?)',(GLOBAL_PID+1,))
    result=analysis.analyze(connection)
    assert not result['evidence_available'] and not result['overlap_measured']
    assert 'No same-process CUPTI device kernel' in result['reason']
    kernel(connection,210,250)
    result=analysis.analyze(connection)
    assert result['evidence_available'] and result['overlap_measured'] and not result['overlap_observed']
    assert result['intersection_union_ns']==0 and result['memcpy_rows_excluded']==1
    connection.close()


@pytest.mark.parametrize('schema',['missing_kernel','unknown_kernel','unknown_nvtx','missing_text_lookup'])
def test_unknown_or_missing_schema_is_explicit_no_evidence(schema):
    connection=sqlite3.connect(':memory:')
    connection.execute('CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,globalTid INTEGER,textId INTEGER)')
    if schema!='missing_kernel':
        connection.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,globalPid INTEGER)' if schema!='unknown_kernel'
                           else 'CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(begin INTEGER,finish INTEGER,pid INTEGER)')
    if schema=='unknown_nvtx':
        connection.execute('DROP TABLE NVTX_EVENTS');connection.execute('CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,text TEXT)')
    result=analysis.analyze(connection)
    assert not result['evidence_available'] and not result['overlap_measured']
    assert result['reason'] and not result['samples']
    connection.close()


def test_incomplete_range_and_invalid_timestamp_do_not_produce_evidence():
    connection=database();kernel(connection,150,200)
    connection.execute('UPDATE NVTX_EVENTS SET end=NULL')
    result=analysis.analyze(connection)
    assert not result['evidence_available'] and 'Incomplete' in result['reason']
    connection.execute('UPDATE NVTX_EVENTS SET end=200')
    connection.execute('UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=100')
    result=analysis.analyze(connection)
    assert not result['evidence_available'] and 'Malformed' in result['reason']
    connection.close()



def test_unknown_kernel_process_id_representation_is_not_guessed():
    connection=database()
    connection.execute('DROP TABLE CUPTI_ACTIVITY_KIND_KERNEL')
    connection.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,globalPid REAL)')
    connection.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(150,200,?)',(float(GLOBAL_PID),))
    result=analysis.analyze(connection)
    assert not result['evidence_available'] and not result['overlap_measured']
    assert 'Unknown CUPTI serialized process ID representation' in result['reason']
    connection.close()


def test_multiple_processes_need_selection_and_samples_are_bounded():
    connection=database();kernel(connection,150,200)
    connection.execute('INSERT INTO NVTX_EVENTS VALUES(100,200,?,?)',((12<<24)+1,'LayerFerry CPU expert layer=1 expert=2'))
    assert not analysis.analyze(connection)['evidence_available']
    for index in range(20):kernel(connection,160+index,170+index)
    result=analysis.analyze(connection,pid=PID,sample_limit=3)
    assert result['evidence_available'] and len(result['samples'])==3
    connection.close()


def test_nested_cpu_ranges_use_union_not_summed_walltime():
    connection=database();kernel(connection,140,180);kernel(connection,160,230,stream=2)
    connection.execute('INSERT INTO NVTX_EVENTS VALUES(130,170,?,?)',(GLOBAL_PID+2,'LayerFerry CPU expert layer=0 expert=2'))
    result=analysis.analyze(connection)
    assert result['cpu_union_ns']==100 and result['gpu_compute_union_ns']==90
    assert result['intersection_union_ns']==60
    connection.close()



def test_capture_warnings_are_retained_and_completeness_is_not_invented():
    connection=database();kernel(connection,150,200)
    connection.execute('CREATE TABLE DIAGNOSTIC_EVENT(severity INTEGER,text TEXT,globalPid INTEGER)')
    connection.execute('INSERT INTO DIAGNOSTIC_EVENT VALUES(2,?,?)',('Not all CUDA events might have been collected.',GLOBAL_PID))
    connection.execute('INSERT INTO DIAGNOSTIC_EVENT VALUES(2,?,?)',('No events from bootstrap process',(12<<24)))
    connection.execute('CREATE TABLE META_DATA_EXPORT(name TEXT,value TEXT)')
    connection.execute('INSERT INTO META_DATA_EXPORT VALUES(?,?)',('EXPORT_PRODUCT_VERSION','2024.5.1.113'))
    result=analysis.analyze(connection)
    assert result['evidence_available'] and result['overlap_observed']
    assert result['capture_warning_count']==1 and len(result['capture_warnings'])==1
    assert result['capture_warnings'][0]['text'].startswith('Not all CUDA')
    assert not result['trace_completeness_verified'] and 'recorded events only' in result['coverage_note']
    assert result['export_metadata']['EXPORT_PRODUCT_VERSION']=='2024.5.1.113'
    connection.close()



def test_windows_localized_export_timestamp_does_not_invalidate_device_evidence():
    connection=database();kernel(connection,150,200)
    connection.execute('CREATE TABLE META_DATA_EXPORT(name TEXT,value TEXT)')
    connection.execute("INSERT INTO META_DATA_EXPORT VALUES('EXPORT_TIME',CAST(X'FF' AS TEXT))")
    result=analysis.analyze(connection)
    assert result['evidence_available'] and result['overlap_observed']
    assert result['export_metadata']=={}
    connection.close()


def test_unknown_diagnostic_schema_is_disclosed_without_guessing_full_coverage():
    connection=database();kernel(connection,150,200)
    connection.execute('CREATE TABLE DIAGNOSTIC_EVENT(message TEXT)')
    result=analysis.analyze(connection)
    assert result['evidence_available'] and result['overlap_observed']
    assert result['diagnostic_schema_status'].startswith('unrecognized')
    assert not result['trace_completeness_verified']
    connection.close()


class Markers:
    def __init__(self,events):self.events=events
    @contextmanager
    def range(self,label):
        self.events.append(('push',label))
        try:yield
        finally:self.events.append(('pop',label))



def test_nvtx_negative_push_result_does_not_abort_or_skip_pop(monkeypatch):
    events=[]
    def push(label):
        events.append(('push',label))
        return -2
    def pop():
        events.append('pop')
        return -2
    monkeypatch.setattr(profile.ct,'CDLL',lambda path: SimpleNamespace(nvtxRangePushA=push,nvtxRangePop=pop))
    marker=profile.HostNVTX(Path('fake-host-only.dll'))
    with marker.range('cpu'):
        events.append('work')
    assert events==[('push',b'cpu'),'work','pop']


def test_pure_host_cpu_marking_restores_backend_and_balances_failure_range():
    events=[]
    def execute(expert,hidden,cancel=None):
        events.append('cpu_execute')
        if hidden=='fail':raise RuntimeError('failure')
        return hidden
    backend=SimpleNamespace(execute=execute)
    with profile.mark_cpu_backend(backend,Markers(events)) as calls:
        assert backend.execute(SimpleNamespace(layer=1,expert_id=5),'ok')=='ok'
        with pytest.raises(RuntimeError,match='failure'):
            backend.execute(SimpleNamespace(layer=1,expert_id=5),'fail')
        assert calls['completed']==1
    assert backend.execute is execute
    assert events==[('push','LayerFerry CPU expert layer=1 expert=5'),'cpu_execute',('pop','LayerFerry CPU expert layer=1 expert=5'),
                    ('push','LayerFerry CPU expert layer=1 expert=5'),'cpu_execute',('pop','LayerFerry CPU expert layer=1 expert=5')]


@pytest.mark.parametrize('failed',['none','decode','drain','sync'])
def test_profiler_stop_and_drain_are_guaranteed_with_cpu_test_doubles(failed):
    events=[]
    def action(name):
        def call():
            events.append(name)
            if failed==name:raise RuntimeError(name)
        return call
    try:
        with profile.capture_scope(action('start'),action('stop'),Markers(events),action('drain'),action('sync')):
            action('decode')()
    except RuntimeError as error:
        assert failed in str(error)
    assert events[0]=='start' and events[-1]=='stop'
    assert 'drain' in events and 'sync' in events
    assert ('pop',profile.CAPTURE_LABEL) in events
