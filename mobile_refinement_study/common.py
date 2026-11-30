"""Frozen two-case scope. No old training source, checkpoint or result is changed."""
import contextlib
import statistics
from pathlib import Path
from datetime import datetime
from mobile_transfer_study.common import ROOT, WEIGHTS, sha, read, write
from mobile_transfer_study import common as original

OUT = ROOT/'results_mobile_refinement'
RUNS = ROOT/'runs/mobile_refinement'
FIG = ROOT/'figures_mobile_refinement'
CONFIGS = ROOT/'configs_mobile_refinement'
SOURCES = original.SOURCES + tuple(f'mobile_refinement_study/{n}.py' for n in ('common','models','train'))
CASES = ('slow_backbone','constant_schedule')

def now(): return datetime.now().astimezone().isoformat(timespec='seconds')
def source_hashes(): return {n:sha(ROOT/n) for n in SOURCES}
def config(case, seed=42):
    assert case in (*CASES,'reference')
    cfg = original.config(True, seed)
    if case == 'slow_backbone': cfg['backbone_ratio'] = .1
    if case == 'constant_schedule': cfg['lr_schedule'] = 'constant_after_warmup'
    return cfg
def run_id(case, seed): return f'{case}_seed{seed}'
def location(name):
    return original.RUNS/'mobile_pretrained_seed42' if name == 'reference_seed42' else RUNS/name
def expected_sources(name):
    return original.source_hashes() if name == 'reference_seed42' else source_hashes()
def result(case, seed): return read(location(run_id(case,seed))/'result.json')
def progress(state, current_run=None, **extra):
    write(OUT/'progress.json',dict(state=state,current_run=current_run,updated_at=now(),**extra))
def assert_inputs():
    original.assert_inputs()
    manifest = read(OUT/'source_manifest.json')
    assert manifest['source_sha256'] == source_hashes(), 'Frozen training source changed; isolate version'
    assert manifest['plan_sha256'] == sha(OUT/'plan.json')
    for name,digest in read(OUT/'input_snapshot.json').items():
        assert sha(ROOT/name) == digest, f'Old input changed: {name}'
def difference(candidate, reference):
    return dict(accuracy=candidate['best_validation_accuracy']-reference['best_validation_accuracy'],
                ce=candidate['best_validation_ce']-reference['best_validation_ce'])
def gate(candidate, reference):
    d=difference(candidate,reference)
    return dict(supported=d['accuracy']>=.002-1e-12 and d['ce']<=1e-12,changes=d,
                rule='validation accuracy gain >=0.002 and hard CE does not increase',
                practical_rule_not_significance_test=True)
def confirmation(case):
    pairs=[dict(seed=s,**difference(result(case,s),result('reference',s))) for s in (42,17,73)]
    acc=statistics.mean(p['accuracy'] for p in pairs);ce=statistics.mean(p['ce'] for p in pairs)
    return dict(supported=acc>=.002-1e-12 and ce<=1e-12 and sum(p['accuracy']>=0 for p in pairs)>=2,
                pairs=pairs,mean_accuracy_change=acc,mean_ce_change=ce,
                rule='mean gain >=0.002, mean hard CE <=0 change, at least2 nonnegative gains',
                practical_rule_not_significance_test=True)
@contextlib.contextmanager
def process_lock():
    import msvcrt
    OUT.mkdir(exist_ok=True)
    with (OUT/'driver.lock').open('a+b') as f:
        f.seek(0);f.write(b'1');f.flush();f.seek(0)
        try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError: raise RuntimeError('A refinement driver is already alive')
        try: yield
        finally: f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
