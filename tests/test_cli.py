from pathlib import Path

from typer.testing import CliRunner

from rag_system import cli
from rag_system.rag import IngestStats


def test_cli_doctor_smoke():
    runner = CliRunner()
    result = runner.invoke(cli.app, ["doctor"])
    assert result.exit_code == 0
    assert "RAG System Doctor" in result.output


def test_cli_ingest_uses_pipeline(monkeypatch, tmp_path: Path):
    class FakePipeline:
        def ingest(self, source_dir=None, reset=False):
            assert source_dir == tmp_path
            assert reset is True
            return IngestStats(str(tmp_path), 1, 2, 2)

    monkeypatch.setattr(cli, "build_pipeline", lambda fake_llm=False: FakePipeline())
    runner = CliRunner()

    result = runner.invoke(cli.app, ["ingest", "--source", str(tmp_path), "--reset"])

    assert result.exit_code == 0
    assert "索引构建完成" in result.output

