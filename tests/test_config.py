from __future__ import annotations

from fer.config import Config


def test_config_roundtrip(tmp_path):
    cfg = Config()
    cfg.model.name = "mobilenetv3_small"
    cfg.aug.variant = "v5"
    cfg.train.num_seeds = 3
    assert cfg.model.name == "mobilenetv3_small"
    assert cfg.aug.variant == "v5"


def test_config_from_yaml():
    import yaml

    raw = {"model": {"name": "efficientnet_b0"}, "aug": {"variant": "v2"}, "train": {"lr": 0.003}}
    cfg = Config.from_dict(raw)
    assert cfg.model.name == "efficientnet_b0"
    assert cfg.model.stem_init == "random"
    assert cfg.aug.variant == "v2"
    assert cfg.train.lr == 0.003


def test_stem_init_variants():
    import pytest
    import torch
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
    from fer.models.factory import get_model

    cfg = Config.from_dict({"model": {"name": "efficientnet_b0", "stem_init": "mean"}})
    assert cfg.model.stem_init == "mean"

    x = torch.randn(2, 1, 48, 48)

    # mean init matches exact channel average of pretrained RGB stem
    m_mean = get_model("efficientnet_b0", num_classes=7, in_channels=1, pretrained=True, stem_init="mean").eval()
    ref_rgb = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT).features[0][0].weight.data
    assert m_mean.model.features[0][0].weight.shape == (32, 1, 3, 3)
    assert torch.allclose(m_mean.model.features[0][0].weight.data, ref_rgb.mean(dim=1, keepdim=True), atol=1e-6)
    with torch.no_grad():
        assert m_mean(x).shape == (2, 7)

    # rgb_repeat preserves 3-channel stem and accepts 1-channel input
    m_rep = get_model("efficientnet_b0", num_classes=7, in_channels=1, pretrained=False, stem_init="rgb_repeat").eval()
    assert m_rep.model.features[0][0].in_channels == 3
    with torch.no_grad():
        assert m_rep(x).shape == (2, 7)

    with pytest.raises(ValueError):
        get_model("efficientnet_b0", num_classes=7, in_channels=1, pretrained=False, stem_init="invalid")
