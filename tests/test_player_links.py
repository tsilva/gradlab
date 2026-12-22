import os
import plistlib
import re
import shlex
import subprocess
import sys
from unittest.mock import Mock, call

import pytest

from gradlab import player_links
from gradlab.game_dashboard import render_row
from gradlab.main import main
from gradlab.model_sources import download_huggingface_model_source

REPO = "example/SuperMarioBros-Nes-v0_Level1-2"
REVISION = "ab" * 20
URL = f"gradlab://play/{REPO}/{REVISION}"
REF = f"hf://{REPO}@{REVISION}"
STAGE = {"id": "1-2", "label": "World 1-2"}


def test_published_row_launch_and_copy_select_same_desktop_source(monkeypatch):
    stage = dict(STAGE, model_url=f"https://huggingface.co/{REPO}/tree/{REVISION}", checkpoint_sha256="0" * 64)
    row = render_row(stage, False, False)
    assert 'aria-label="Play in GradLab for World 1-2"' in row
    assert 'aria-label="Copy command for World 1-2"' in row
    link, = re.findall(r'href="(gradlab:[^"]+)"', row)
    command, = re.findall(r'data-command="([^"]+)"', row)
    assert link == URL
    assert command == f"gradlab play {REF}"

    application = Mock(return_value=0)
    monkeypatch.setattr("gradlab.play_web.run_web_player_application", application)
    monkeypatch.setattr("gradlab.play_catalog_authority.scrub_protected_environment", lambda: None)
    monkeypatch.delenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", raising=False)
    assert player_links.open_link([link]) == 0
    assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert main(shlex.split(command)[1:]) == 0
    assert application.call_count == 2
    for invocation in application.call_args_list:
        host, args = invocation.args
        assert not args.no_open
        source = host.snapshot()["app"]["source"]
        assert source["kind"] == "huggingface"
        assert source["value"] == REF


def test_no_actions_without_a_published_checkpoint():
    row = render_row(STAGE, True, True)
    assert "gradlab://" not in row and "data-command" not in row


@pytest.mark.parametrize("repo", ["bad/model;echo", "bad/repo$(id)", "bad/r%20x", "bad/a..b", 'bad/"x'])
def test_unsafe_repositories_never_reach_the_clipboard(repo):
    stage = dict(STAGE, model_url=f"https://huggingface.co/{repo}/tree/{REVISION}", checkpoint_sha256="0" * 64)
    with pytest.raises(ValueError):
        render_row(stage, False, False)


@pytest.mark.parametrize("argv", [
    [], [URL, "--no-open"], ["--register-links"], [REF], ["file:///tmp/model"],
    [URL.replace(REVISION, "main")], [URL[:-1]], [URL + "?run=1"], [URL + "#fragment"],
    [URL + "\n"], [URL.replace("play/", "train/")], [URL.replace(REPO, "owner/%2e%2e")],
])
def test_link_handler_rejects_noncanonical_arguments(argv, monkeypatch):
    play = Mock()
    monkeypatch.setattr("gradlab.play.main", play)
    with pytest.raises(SystemExit):
        player_links.open_link(argv)
    play.assert_not_called()


def test_pinned_revision_mismatch_stops_before_download(tmp_path, monkeypatch):
    api = Mock()
    api.model_info.return_value.sha = "0" * 40
    monkeypatch.setattr("huggingface_hub.HfApi", lambda: api)
    with pytest.raises(SystemExit, match="different commit"):
        download_huggingface_model_source(REF, root=tmp_path)
    api.model_info.assert_called_once_with(repo_id=REPO, revision=REVISION)
    api.list_repo_files.assert_not_called()


def test_registration_is_explicit_and_exclusive(monkeypatch, tmp_path):
    register = Mock(return_value=tmp_path)
    monkeypatch.setattr(player_links, "register_links", register)
    with pytest.raises(SystemExit):
        main(["play", "--register-links", REF])
    register.assert_not_called()
    assert main(["play", "--register-links"]) == 0
    register.assert_called_once_with()


def test_linux_desktop_launcher(monkeypatch, tmp_path):
    monkeypatch.setattr(player_links.shutil, "which", lambda name: "/usr/bin/xdg-mime")
    run = Mock()
    run.return_value.stdout = "gradlab-player-links.desktop\n"
    monkeypatch.setattr(subprocess, "run", run)
    target = player_links._register_linux(tmp_path, "/a path/100%/bin/python")
    assert 'Exec="/a path/100%%/bin/python" -I -m gradlab.player_links %u\n' in target.read_text()
    assert "MimeType=x-scheme-handler/gradlab;" in target.read_text()
    mime = "x-scheme-handler/gradlab"
    assert run.call_args_list == [
        call(["xdg-mime", "default", target.name, mime], check=True),
        call(["xdg-mime", "query", "default", mime], check=True, capture_output=True, text=True),
    ]
    run.return_value.stdout = "other.desktop\n"
    with pytest.raises(ValueError, match="did not select"):
        player_links._register_linux(tmp_path, sys.executable)


@pytest.mark.skipif(sys.platform != "darwin", reason="requires macOS applet compiler")
def test_mac_compiles_signed_handler_and_preserves_previous_on_failure(tmp_path, monkeypatch):
    # Exercise the actual compiler and signer without registering a test app.
    monkeypatch.setattr(player_links, "_LSREGISTER", "/usr/bin/true")
    app = player_links._register_mac(tmp_path, sys.executable)
    metadata = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    assert metadata["CFBundleURLTypes"][0]["CFBundleURLSchemes"] == ["gradlab"]
    subprocess.run(["/usr/bin/codesign", "--verify", app], check=True)
    monkeypatch.setattr(player_links, "_LSREGISTER", "/usr/bin/false")
    before = app.stat().st_ino
    with pytest.raises(subprocess.CalledProcessError):
        player_links._register_mac(tmp_path, sys.executable)
    assert app.stat().st_ino == before
