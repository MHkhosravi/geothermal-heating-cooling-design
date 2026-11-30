import json

from geohack2026.cli import main


def test_validate_command_returns_success_for_valid_design(capsys):
    exit_code = main(["validate", "configs/examples/validation-smoke.json"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "VALID" in captured.out


def test_validate_command_reports_machine_readable_issue_code(tmp_path, capsys):
    path = tmp_path / "invalid.json"
    path.write_text(
        json.dumps(
            {
                "metadata": {"name": "invalid", "units": {}},
                "components": {},
                "boundary_inputs": [],
                "connections": [],
            }
        ),
        encoding="utf-8",
    )

    exit_code = main(["validate", str(path)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "design.no_components" in captured.out
