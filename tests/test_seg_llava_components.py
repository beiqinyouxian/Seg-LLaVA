import torch

from segllava.model.connector.seg_connector import SegMoFMLP


class Config:
    vision_hidden_size = 4
    hidden_size = 6


def test_seg_connector_shape_and_interleave():
    connector = SegMoFMLP(Config())
    raw = torch.randn(2, 3, 4)
    mask = torch.randn(2, 3, 4)
    output = connector((raw, mask))
    assert output.shape == (2, 6, 6)
    assert torch.equal(output[:, 0::2], connector.image_projector(raw))
    assert torch.equal(output[:, 1::2], connector.mask_projector(mask))


def test_seg_connector_rejects_mismatched_patch_counts():
    connector = SegMoFMLP(Config())
    raw = torch.randn(1, 3, 4)
    mask = torch.randn(1, 2, 4)
    try:
        connector((raw, mask))
    except ValueError as exc:
        assert "must match" in str(exc)
    else:
        raise AssertionError("expected a ValueError")
