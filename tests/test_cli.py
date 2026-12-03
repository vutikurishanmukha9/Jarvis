"""
Unit and integration tests for J.A.R.V.I.S. CLI interface.
"""

from click.testing import CliRunner

from cli import cli


def test_cli_help():
    """Verify that CLI help displays cleanly with all registered commands."""
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "J.A.R.V.I.S." in result.output
    assert "chat" in result.output
    assert "goal" in result.output
    assert "ats" in result.output
    assert "doc" in result.output
    assert "vision" in result.output
    assert "web" in result.output
    assert "workspace" in result.output
    assert "voice" in result.output
    assert "gateway" in result.output


def test_cli_workspace_command():
    """Verify that workspace list command executes cleanly."""
    runner = CliRunner()
    result = runner.invoke(cli, ["workspace"])
    assert result.exit_code == 0
    assert "Workspace Deliverables" in result.output


def test_cli_workspace_clean():
    """Verify that workspace clean command executes cleanly."""
    runner = CliRunner()
    result = runner.invoke(cli, ["workspace", "--clean"])
    assert result.exit_code == 0
    assert "Cleaned" in result.output


def test_cli_ats_displays_compensation_from_career_result(tmp_path, monkeypatch):
    from src.modules.career import career_bridge

    resume = tmp_path / "resume.txt"
    resume.write_text("Software engineer with experience in Python, SQL, and Django.", encoding="utf-8")
    description = tmp_path / "description.txt"
    description.write_text("Seeking a Python engineer familiar with SQL.", encoding="utf-8")
    monkeypatch.setattr(
        career_bridge, "analyze_resume", lambda _: ("Software Engineer", [], 2_000_000, {"features": {}})
    )

    result = CliRunner().invoke(cli, ["ats", str(resume), str(description)], terminal_width=120)

    assert result.exit_code == 0, result.output
    assert "1,700,000" in result.output
    assert "2,300,000" in result.output
