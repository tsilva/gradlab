"""Per-user desktop launchers for pinned, public dashboard checkpoints."""

from __future__ import annotations

import json
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from gradlab.game_dashboard import playback_ref

_BUNDLE_ID = "org.gradlab.player-links"
_LSREGISTER = (
    "/System/Library/Frameworks/CoreServices.framework/Frameworks/"
    "LaunchServices.framework/Support/lsregister"
)
_MIME = "x-scheme-handler/gradlab"
_DESKTOP_NAME = "gradlab-player-links.desktop"


def _register_mac(directory: Path, python: str) -> Path:
    # Apple events deliver URLs to an application bundle, not to argv. Pass the
    # event as one NSTask argument, without evaluating it as a script or shell.
    script = f'''use framework "Foundation"
use scripting additions
on open location linkURL
    set launchArgs to {{"-I", "-m", "gradlab.player_links", linkURL}}
    current application's NSTask's launchedTaskWithLaunchPath:{json.dumps(python, ensure_ascii=False)} arguments:launchArgs
end open location
'''
    target = directory / "GradLab Links.app"
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp) / target.name
        info = Path("Contents/Info.plist")
        if target.is_symlink() or (
            target.exists() and plistlib.loads((target / info).read_bytes()).get("CFBundleIdentifier") != _BUNDLE_ID
        ):
            raise ValueError(f"Refusing to replace another application at {target}")
        subprocess.run(["/usr/bin/osacompile", "-o", staged, "-"], input=script, text=True, check=True)
        metadata = plistlib.loads((staged / info).read_bytes())
        metadata.update(
            CFBundleIdentifier=_BUNDLE_ID,
            CFBundleURLTypes=[{"CFBundleURLSchemes": ["gradlab"], "CFBundleTypeRole": "Viewer"}],
            LSUIElement=True,
        )
        (staged / info).write_bytes(plistlib.dumps(metadata))
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", staged], check=True)
        previous = Path(tmp) / "previous.app"
        if target.exists():
            target.rename(previous)
        try:
            staged.rename(target)
            subprocess.run([_LSREGISTER, "-f", target], check=True)
        except BaseException:
            if target.exists():
                target.rename(staged)
            if previous.exists():
                previous.rename(target)
            raise
    return target


def _register_linux(directory: Path, python: str) -> Path:
    if not shutil.which("xdg-mime"):
        raise ValueError("Install xdg-utils to register desktop links on Linux")
    # Desktop Entry Exec quoting is applied after unescaping the string value.
    quoted = "".join("\\" + char if char in '\\"$\x60' else char for char in python)
    quoted = quoted.replace("\\", "\\\\").replace("%", "%%")
    entry = (
        "[Desktop Entry]\nType=Application\nName=GradLab Player\nNoDisplay=true\nTerminal=false\n"
        f'Exec="{quoted}" -I -m gradlab.player_links %u\nMimeType={_MIME};\n'
    )
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / _DESKTOP_NAME
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp) / target.name
        staged.write_text(entry, encoding="utf-8")
        staged.replace(target)
    subprocess.run(["xdg-mime", "default", target.name, _MIME], check=True)
    result = subprocess.run(["xdg-mime", "query", "default", _MIME], check=True, capture_output=True, text=True)
    if result.stdout.strip() != target.name:
        raise ValueError("The desktop did not select GradLab for gradlab:// links")
    return target


def register_links() -> Path:
    # Preserve the virtual environment path, even when python is a symlink.
    python = sys.executable
    if not os.path.isabs(python) or any(ord(char) < 32 for char in python):
        raise ValueError("Expected an absolute Python executable path without control characters")
    if sys.platform == "darwin":
        return _register_mac(Path.home() / "Applications", python)
    if sys.platform == "linux":
        data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
        if not data.is_absolute():
            raise ValueError("XDG_DATA_HOME must be absolute")
        return _register_linux(data / "applications", python)
    raise ValueError("Desktop links require macOS or Linux. Use Copy command instead.")


def open_link(argv: list[str]) -> int:
    if len(argv) != 1:
        raise SystemExit("Expected one GradLab dashboard link")
    try:
        ref = playback_ref(argv[0])
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    from gradlab.play import main

    return main([ref])


if __name__ == "__main__":
    raise SystemExit(open_link(sys.argv[1:]))
