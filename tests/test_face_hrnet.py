import torch

from src.face.hrnet import build_hrnet_w18


def test_hrnet_w18_shape_parameter_count_and_eval_determinism():
    torch.manual_seed(20261126)
    model = build_hrnet_w18(num_landmarks=68).eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"HRNet-W18 parameters: {parameter_count:,}")
    assert 9_000_000 < parameter_count < 10_000_000

    images = torch.randn(2, 3, 256, 256)
    with torch.inference_mode():
        first = model(images)
        second = model(images)
    assert first.shape == (2, 68, 64, 64)
    assert torch.equal(first, second)
