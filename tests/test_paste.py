"""Pasting into a terminal must never turn the text's newlines into Enter."""

import subprocess

import pytest

from conftest import dd


class TestOneLineForTerminal:
    def test_single_line_unchanged(self):
        assert dd._one_line_for_terminal("Just one line.") == "Just one line."

    def test_paragraphs_and_bullets_joined(self):
        text = ("There are two things:\n\n- The linker fails.\n\t- On big images.\n"
                "- A board is off.\n\nThat's all.")
        assert dd._one_line_for_terminal(text) == (
            "There are two things: The linker fails. On big images. "
            "A board is off. That's all.")

    def test_keeps_hyphens_inside_a_line(self):
        assert dd._one_line_for_terminal("a - b\nc") == "a - b c"


@pytest.fixture
def x11_terminal(monkeypatch):
    """A focused Ghostty window on X11; records every command run."""
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        if argv[:2] == ["xdotool", "getactivewindow"]:
            return subprocess.CompletedProcess(argv, 0, stdout="42\n")
        if argv[0] == "xprop":
            return subprocess.CompletedProcess(
                argv, 0, stdout='WM_CLASS(STRING) = "ghostty", "com.mitchellh.ghostty"\n')
        return subprocess.CompletedProcess(argv, 0, stdout=b"")

    class FakePopen:
        def __init__(self, argv, **kwargs):
            calls.append((argv, kwargs))
            self.stdin = self

        def write(self, data): pass
        def close(self): pass
        def terminate(self): pass
        def wait(self, timeout=None): pass

    monkeypatch.setattr(dd.subprocess, "run", fake_run)
    monkeypatch.setattr(dd.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(dd.time, "sleep", lambda s: None)
    return calls


def test_paste_reads_clipboard_with_stdin_closed(x11_terminal):
    """An xclip wrapper that reads stdin first must not stall the paste."""
    dd._paste_x11("Point one.\n\nPoint two.")
    reads = [kw for argv, kw in x11_terminal if "-o" in argv]
    assert reads and all(kw.get("stdin") is subprocess.DEVNULL for kw in reads)
    assert (["xdotool", "key", "--clearmodifiers", "ctrl+shift+v"], ) in [
        (argv,) for argv, _ in x11_terminal]


def test_read_clipboard_closes_stdin(monkeypatch):
    """save-edit's clipboard read must not wait on a terminal's stdin."""
    seen = []

    def fake_run(argv, **kwargs):
        seen.append(kwargs.get("stdin"))
        return subprocess.CompletedProcess(argv, 0, stdout="edited")

    monkeypatch.setattr(dd.subprocess, "run", fake_run)
    assert dd.read_clipboard() == "edited"
    assert seen and all(s is subprocess.DEVNULL for s in seen)


def test_unreadable_clipboard_still_pastes(x11_terminal, monkeypatch):
    """A clipboard that can't be saved must not abandon the clipboard paste."""
    fake_run = dd.subprocess.run

    def reads_time_out(argv, **kwargs):
        if "-o" in argv:
            raise subprocess.TimeoutExpired(argv, 0.5)
        return fake_run(argv, **kwargs)

    monkeypatch.setattr(dd.subprocess, "run", reads_time_out)
    dd._paste_x11("Point one.\n\nPoint two.")
    argvs = [argv for argv, _ in x11_terminal]
    assert ["xdotool", "key", "--clearmodifiers", "ctrl+shift+v"] in argvs
    assert not any(a[:2] == ["xdotool", "type"] for a in argvs)
    assert ["xdotool", "key", "--clearmodifiers", "Return"] not in argvs


def test_terminal_fallback_types_one_line(x11_terminal, monkeypatch):
    """If the paste itself fails, the typed fallback sends no Enter."""
    typed = []
    monkeypatch.setattr(dd, "_xdotool_type", typed.append)
    fake_run = dd.subprocess.run

    def failing_paste(argv, **kwargs):
        if argv == ["xdotool", "key", "--clearmodifiers", "ctrl+shift+v"]:
            raise subprocess.CalledProcessError(1, argv)
        return fake_run(argv, **kwargs)

    monkeypatch.setattr(dd.subprocess, "run", failing_paste)
    dd._paste_x11("Point one.\n\n- Item.")
    assert typed == ["Point one. Item."]
