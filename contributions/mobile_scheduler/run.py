"""Check inputs or run the frozen MobileNet constant-after-warmup control.

This wrapper has a NEW source identity. Historical training sources stay byte
identical. Historical whole-workspace assertions are replaced only by explicit
source/data/V1-weight checks; no historical checkpoint is accepted as a resume.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONTRACT = REPO / 'results_mobile_refinement/portable_inputs.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(temporary, path)


def identity(data, weights):
    """Read-only input preflight, without importing torch or starting training."""
    contract = read(CONTRACT)
    frozen = read(REPO / contract['frozen_source_manifest'])
    actual = {name:sha(REPO/name) for name in frozen['source_sha256']}
    if len(actual) != 12 or actual != frozen['source_sha256']:
        raise ValueError('The frozen twelve-source package differs')
    if sha(REPO/'results_mobile_refinement/plan.json') != frozen['plan_sha256']:
        raise ValueError('Historical plan differs')
    if sha(REPO/contract['config']) != contract['config_sha256']:
        raise ValueError('The fixed seed42 configuration differs')
    cfg = read(REPO/contract['config'])
    if not (cfg['seed']==42 and cfg['epochs']==60 and cfg['warmup_epochs']==5 and
            cfg['lr_schedule']=='constant_after_warmup' and cfg['backbone_ratio']==1.0 and
            cfg['pretrained'] and cfg['architecture']=='mobilenet_v3_small'):
        raise ValueError('Only the recorded constant-schedule seed42 case is supported')
    for name, expected in contract['evidence_sha256'].items():
        if sha(REPO/name) != expected:
            raise ValueError('Historical evidence differs: '+name)
    for name, expected in contract['data_sha256'].items():
        if sha(data/name) != expected:
            raise ValueError('Fixed data metadata differs: '+name)
    manifest = read(data/'dataset_manifest.json')
    split = read(data/'splits/train_validation_seed42.json')
    train, validation = split['train_indices'], split['validation_indices']
    if not (len(train)==45000 and len(validation)==5000 and len(set(train))==45000 and
            len(set(validation))==5000 and not set(train)&set(validation) and
            set(train)|set(validation)==set(range(50000))):
        raise ValueError('Invalid fixed partition')
    batches = {}
    for item in manifest['official_train_batches']:
        name = Path(item['file'].replace('\\','/')).name
        digest = sha(data/'raw/cifar-10-batches-py'/name)
        if digest != item['sha256']:
            raise ValueError('Official training batch differs: '+name)
        batches[name] = digest
    if len(batches) != 5:
        raise ValueError('Expected all five official training batches')
    if sha(weights) != contract['pretrained_sha256']:
        raise ValueError('Expected the full original MobileNet V1 weight SHA256')
    extras = ('contributions/mobile_scheduler/__init__.py','contributions/mobile_scheduler/run.py',
              'mobile_refinement_study/__init__.py')
    return {'kind':'portable_mobile_scheduler_v1', 'legacy_source_sha256':actual,
            'adapter_source_sha256':{name:sha(REPO/name) for name in extras},
            'config_sha256':contract['config_sha256'], 'contract_sha256':sha(CONTRACT),
            'data_sha256':contract['data_sha256'], 'official_train_batch_sha256':batches,
            'pretrained_sha256':contract['pretrained_sha256'],
            'identity_note':'new wrapper plus frozen twelve sources; not an original twelve-source checkpoint'}


def prepare_output(output, data, weights, expected):
    for source in (REPO, data, weights):
        if output == source or source.is_relative_to(output):
            raise ValueError('Output must not contain the checkout or any input')
    if output.is_relative_to(REPO) or output.is_relative_to(data):
        raise ValueError('Output must be outside the checkout and input data')
    marker = output/'portable_mobile_scheduler_identity.json'
    if marker.exists():
        if read(marker) != expected:
            raise ValueError('Output belongs to different inputs/sources')
    elif output.exists() and any(output.iterdir()):
        raise ValueError('Refusing an unrelated output or historical checkpoint directory')
    else:
        output.mkdir(parents=True, exist_ok=True)
        write(marker, expected)
        write(output/'input_paths.json', {'data_dir':str(data),'weights':str(weights)})


@contextlib.contextmanager
def process_lock(output):
    path = output/'active_driver.lock'
    descriptor = os.open(path, os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        path.unlink(missing_ok=True)


@contextlib.contextmanager
def training_scope(data, weights, output, expected):
    import data as data_module
    import mobile_refinement_study.train as core
    import mobile_transfer_study.models as mobile_models
    environment = read(REPO/read(CONTRACT)['raw_environment'])
    weight_identity = dict(environment['pretraining_identity'])
    weight_identity.pop('loaded', None)
    metadata = output/'portable_weight_metadata'
    write(metadata/'weights.json', weight_identity)
    bindings = [(data_module,'ROOT'),(core,'ROOT'),(core,'RUNS'),(core,'OUT'),
                (core,'assert_inputs'),(core,'source_hashes'),
                (mobile_models,'WEIGHTS'),(mobile_models,'OUT')]
    previous = [(module,name,getattr(module,name)) for module,name in bindings]

    def check():
        if identity(data, weights) != expected:
            raise ValueError('Frozen inputs or sources changed during this invocation')

    combined = {**expected['legacy_source_sha256'], **expected['adapter_source_sha256']}

    class RoutedRoot:
        def __truediv__(self, relative):
            parts = Path(relative).parts
            if parts and parts[0] == 'data':
                return data.joinpath(*parts[1:])
            return output / relative

    try:
        # data.training_data stays unchanged and sees the supplied immutable data/.
        data_module.ROOT = RoutedRoot()
        core.ROOT = RoutedRoot()
        core.RUNS, core.OUT = output/'runs', output
        core.assert_inputs = check
        core.source_hashes = lambda:dict(combined)
        mobile_models.WEIGHTS, mobile_models.OUT = weights, metadata
        yield core
    finally:
        for module,name,value in reversed(previous):
            setattr(module,name,value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True, help='directory containing raw/, splits/, normalization.json and dataset_manifest.json')
    parser.add_argument('--weights', required=True, help='original MobileNetV3-Small V1 .pth; full SHA is checked')
    parser.add_argument('--output-dir', help='new isolated output root; required unless --check-inputs')
    parser.add_argument('--check-inputs', action='store_true', help='read-only checks; no torch import, model construction or training')
    parser.add_argument('--stop-after', type=int, choices=(1,3,8), help='optional GPU continuity preflight; configured horizon remains60')
    args = parser.parse_args(argv)
    data, weights = Path(args.data_dir).resolve(), Path(args.weights).resolve()
    expected = identity(data, weights)
    if args.check_inputs:
        print(json.dumps({'passed':True,'training_started':False,'identity':expected},ensure_ascii=False))
        return
    if not args.output_dir:
        parser.error('--output-dir is required for training')
    output = Path(args.output_dir).resolve()
    prepare_output(output, data, weights, expected)
    with process_lock(output), training_scope(data, weights, output, expected) as core:
        cfg = read(REPO/read(CONTRACT)['config'])
        result = core.run(cfg, 'constant_schedule_seed42', args.stop_after)
        if identity(data, weights) != expected:
            raise ValueError('Input identity changed')
        write(output/'portable_provenance.json', {'identity':expected,'result':result,
              'legacy_checkpoint_identity_claimed':False,'gpu_full_reproduction_claimed':False})
        print(json.dumps(result,ensure_ascii=False))


if __name__ == '__main__':
    main()
