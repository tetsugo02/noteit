from pathlib import Path
from unittest.mock import Mock

import pytest
from transcription_worker import backends


@pytest.mark.parametrize(
    "executable",
    ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"],
)
def test_upload_finds_homebrew_ffmpeg_without_shell_path(monkeypatch, executable):
    monkeypatch.setattr(backends.sys, "platform", "darwin")
    which = Mock(side_effect=[None, executable])
    monkeypatch.setattr(backends.shutil, "which", which)
    run = Mock()
    monkeypatch.setattr(backends.subprocess, "run", run)

    backends.compress_for_upload(Path("meeting.m4a"), Path("audio.ogg"))

    assert which.call_args_list[0].args == ("ffmpeg",)
    assert which.call_args_list[1].kwargs["path"] == (
        "/opt/homebrew/bin:/usr/local/bin"
    )
    assert run.call_args.args[0][0] == executable
    assert run.call_args.kwargs["check"] is True


def test_upload_prefers_ffmpeg_on_path(monkeypatch):
    monkeypatch.setattr(backends.sys, "platform", "darwin")
    which = Mock(return_value="/custom/bin/ffmpeg")
    monkeypatch.setattr(backends.shutil, "which", which)
    run = Mock()
    monkeypatch.setattr(backends.subprocess, "run", run)

    backends.compress_for_upload(Path("meeting.m4a"), Path("audio.ogg"))

    which.assert_called_once_with("ffmpeg")
    assert run.call_args.args[0][0] == "/custom/bin/ffmpeg"


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_missing_ffmpeg_explains_installation(monkeypatch, platform):
    monkeypatch.setattr(backends.sys, "platform", platform)
    which = Mock(return_value=None)
    monkeypatch.setattr(backends.shutil, "which", which)
    run = Mock()
    monkeypatch.setattr(backends.subprocess, "run", run)

    with pytest.raises(RuntimeError, match="brew install ffmpeg"):
        backends.compress_for_upload(Path("meeting.m4a"), Path("audio.ogg"))

    assert which.call_count == (2 if platform == "darwin" else 1)
    run.assert_not_called()
