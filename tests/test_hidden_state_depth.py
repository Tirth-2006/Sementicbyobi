import pytest

from scripts.hidden_states.evaluate_post_token_hidden_state_dispersion import (
    resolve_relative_hidden_state_depth,
)


@pytest.mark.parametrize(
    ("depth", "expected_index", "expected_label"),
    [
        ("50%", 14, "50pct"),
        ("75%", 21, "75pct"),
        ("last", 28, "last"),
        ("0.5", 14, "50pct"),
    ],
)
def test_relative_hidden_state_depth_is_model_size_independent(
    depth, expected_index, expected_label
):
    assert resolve_relative_hidden_state_depth(28, depth) == (
        expected_index,
        expected_label,
    )
    index, _ = resolve_relative_hidden_state_depth(32, depth)
    if depth == "50%":
        assert index == 16
    elif depth == "75%":
        assert index == 24
    elif depth == "last":
        assert index == 32


@pytest.mark.parametrize("depth", ["-1%", "101%", "nan", "middle"])
def test_invalid_relative_hidden_state_depth_is_rejected(depth):
    with pytest.raises(ValueError):
        resolve_relative_hidden_state_depth(28, depth)


def test_relative_hidden_state_depth_requires_positive_layer_count():
    with pytest.raises(ValueError, match="layer_count"):
        resolve_relative_hidden_state_depth(0, "last")


def test_post_token_cli_help_formats_percent_values(capsys):
    from scripts.hidden_states.evaluate_post_token_hidden_state_dispersion import main

    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0
    assert "50%, 75%, or last" in capsys.readouterr().out
