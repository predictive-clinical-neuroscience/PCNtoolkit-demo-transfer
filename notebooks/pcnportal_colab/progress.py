"""Progress bars for pcnportal_colab.ipynb.

Only the standard library and IPython, so it can run before PCNtoolkit is installed.
"""

from __future__ import annotations

import re
import subprocess
import sys
import threading
import time


class Bar:
    """A progress bar in the notebook output that updates in place.

    Parameters
    ----------
    label : str
        What is running, e.g. "Installing PCNtoolkit".
    """

    def __init__(self, label: str) -> None:
        self.label = label
        self.start = time.time()
        self._last = 0.0
        self._handle = None
        try:
            from IPython import get_ipython
            from IPython.display import HTML, display

            if get_ipython() is not None:
                self._handle = display(HTML(self._html(0.0, "starting")), display_id=True)
        except ImportError:
            pass

    def _html(self, frac: float, text: str, done: bool = False) -> str:
        pct = int(round(frac * 100))
        color = "#0072B2"
        return (
            "<div style='font:15px sans-serif;max-width:620px;margin:6px 0'>"
            f"<div style='display:flex;justify-content:space-between'><b>{self.label}</b>"
            f"<span style='color:#5a5a5a'>{text}</span></div>"
            "<div style='height:10px;background:#e3e3de;border-radius:5px;margin-top:4px;overflow:hidden'>"
            f"<div style='height:100%;width:{pct}%;background:{color};transition:width .3s'></div></div>"
            f"<div style='font-size:13px;color:#5a5a5a;margin-top:2px'>{'done' if done else f'{pct}%'}</div></div>"
        )

    def update(self, frac: float, text: str = "", force: bool = False) -> None:
        """Show ``frac`` (0 to 1) and a short text; redraws at most 4 times a second."""
        now = time.time()
        if not force and now - self._last < 0.25:
            return
        self._last = now
        if self._handle is not None:
            from IPython.display import HTML

            self._handle.update(HTML(self._html(min(max(frac, 0.0), 1.0), text)))

    def time_left(self, frac: float) -> str:
        """'about N s left', from how fast it went so far."""
        elapsed = time.time() - self.start
        if frac < 0.03 or elapsed < 2:
            return "estimating time left"
        left = elapsed / frac * (1 - frac)
        return f"about {_fmt(left)} left"

    def finish(self) -> None:
        if self._handle is not None:
            from IPython.display import HTML

            self._handle.update(HTML(self._html(1.0, f"took {_fmt(time.time() - self.start)}", done=True)))


def _fmt(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 60} min {s % 60:02d} s" if s >= 60 else f"{max(s, 1)} s"


def pip_install(spec: str, expected_s: float = 120) -> None:
    """pip install with a progress bar.

    pip cannot say how far it is, so the bar follows the clock (``expected_s``)
    and jumps ahead when pip reaches its install phase.

    Parameters
    ----------
    spec : str
        What to install, e.g. "pcntoolkit @ git+https://...".
    expected_s : float
        Typical install time on Colab.

    Raises
    ------
    RuntimeError
        If pip fails; the message says what to do.
    """
    bar = Bar("Installing PCNtoolkit")
    proc = subprocess.Popen([sys.executable, "-m", "pip", "install", "--progress-bar", "off", spec],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines: list[str] = []
    state = {"phase": "downloading", "pkg": ""}

    def read() -> None:
        for line in proc.stdout:
            lines.append(line)
            m = re.match(r"\s*(Collecting|Downloading)\s+([A-Za-z0-9_.\-]+)", line)
            if m:
                state["pkg"] = m.group(2).split("-")[0]
            if line.startswith("Installing collected packages"):
                state["phase"] = "installing"

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    while proc.poll() is None:
        elapsed = time.time() - bar.start
        frac = min(elapsed / expected_s, 0.9)
        if state["phase"] == "installing":
            frac = max(frac, 0.8)
            text = "installing packages"
        else:
            text = f"downloading {state['pkg']}" if state["pkg"] else "downloading"
        left = max(expected_s - elapsed, 0)
        text += f" · about {_fmt(left)} left" if left > 5 else " · almost done"
        bar.update(min(frac, 0.95), text)
        time.sleep(0.5)
    reader.join(timeout=5)
    if proc.returncode:
        print("".join(lines[-40:]))
        raise RuntimeError("Installing PCNtoolkit failed. Choose Runtime > Disconnect and delete runtime, "
                           "then Runtime > Run all again.")
    bar.finish()
