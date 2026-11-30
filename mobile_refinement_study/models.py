"""Original MobileNet and fixed V1 identity; only the parameter LR grouping is new."""
from mobile_transfer_study.models import build, metadata, weight_identity

def parameter_groups(model,cfg):
    ratio=cfg['backbone_ratio']
    if ratio == 1.0:
        # Preserve old group ordering and optimizer arithmetic exactly.
        return [{'params':[p for p in model.parameters() if p.requires_grad]}]
    assert ratio == .1 and cfg['pretrained'] and cfg['architecture']=='mobilenet_v3_small'
    head=list(model.backbone.classifier[-1].parameters())
    head_ids={id(p) for p in head}
    backbone=[p for p in model.parameters() if id(p) not in head_ids]
    assert len({id(p) for p in backbone+head})==len(list(model.parameters()))
    assert all(p.requires_grad for p in backbone+head)
    return [{'params':backbone,'lr':cfg['learning_rate']*ratio},
            {'params':head,'lr':cfg['learning_rate']}]
