#!/usr/bin/env python3
"""AR2 Key Map for Linux.

A window with the interactive Apocalypse Rising 2 key map and route planner, plus an
overlay that lays the key markers (or your planned route) over the game's own map. The
overlay follows the game map's zoom and pan, finds your player pin, and its markers and
side panel can be clicked while everything else lets clicks through to the game.
"""

import json
import os
import select
import sys
import threading
import time
from pathlib import Path

# Run on XWayland: there the overlay can be an override-redirect window that KWin keeps
# above fullscreen games, with an input area we control. Native Wayland allows neither.
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import numpy as np
from PyQt6.QtCore import QObject, QRectF, Qt, QThread, QTimer, QUrl, QUrlQuery, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QFont, QGuiApplication, QImage, QPainter, QPen
from PyQt6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWidgets import (QApplication, QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                             QGroupBox, QLabel, QMainWindow, QMessageBox, QPushButton, QVBoxLayout,
                             QWidget)

import capture
import vision

HERE = Path(__file__).resolve().parent
PAGE = HERE / "index.html"
MAP_IMAGE = HERE / "map.webp"
MAP_W, MAP_H = vision.MAP_W, vision.MAP_H
CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "ar2-keymap"
CONFIG_FILE = CONFIG_DIR / "config.json"
DATA_DIR = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "ar2-keymap"

DEFAULT_CONFIG = {
    "overlay_mode": False,
    "track_position": True,
    "keys": {"overlay_mode": "KEY_F8", "fine_tune": "SHIFT+KEY_F8", "map": "KEY_M"},
    "capture": {"mode": "window", "restore_token": None, "window_offset": None, "window_size": None},
    "overlay": {"marker_scale": 1.0, "panel": True, "show_picture": False},
    "correction": None,   # fine-tune on top of the automatic match: [dx, dy, sx, sy]
    "screen": None,       # monitor the game runs on; None means the primary one
}


def load_config():
    try:
        saved = json.loads(CONFIG_FILE.read_text())
    except (OSError, ValueError):
        saved = {}
    cfg = {**DEFAULT_CONFIG, **saved}
    for part in ("keys", "capture", "overlay"):
        cfg[part] = {**DEFAULT_CONFIG[part], **(saved.get(part) or {})}
    if cfg["keys"].get("fine_tune") == "KEY_F9":   # F9 is Roblox's developer console
        cfg["keys"]["fine_tune"] = DEFAULT_CONFIG["keys"]["fine_tune"]
    cfg.pop("calibration", None)
    return cfg


def save_config(cfg):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))


def pretty(combo):
    return "+".join(p.replace("KEY_", "").title() if p.startswith("KEY_") else p.title() for p in combo.split("+"))


def page_url(mode):
    url = QUrl.fromLocalFile(str(PAGE))
    query = QUrlQuery()
    query.addQueryItem("mode", mode)
    url.setQuery(query)
    return url


def game_screen(cfg):
    for s in QGuiApplication.screens():
        if s.name() == cfg["screen"]:
            return s
    return QGuiApplication.primaryScreen()


def screen_box(screen):
    """Where this monitor sits inside a whole-desktop screenshot, in pixels."""
    v, g, dpr = screen.virtualGeometry(), screen.geometry(), screen.devicePixelRatio()
    return (round((g.x() - v.x()) * dpr), round((g.y() - v.y()) * dpr),
            round(g.width() * dpr), round(g.height() * dpr))


def corrected(view, corr):
    if not view or not corr:
        return view
    ox, oy, mx, my = view
    dx, dy, sx, sy = corr
    return ox + dx * mx, oy + dy * my, mx * sx, my * sy


# ---------- global hotkeys ----------

MODIFIERS = {"KEY_LEFTSHIFT": "SHIFT", "KEY_RIGHTSHIFT": "SHIFT", "KEY_LEFTCTRL": "CTRL", "KEY_RIGHTCTRL": "CTRL",
             "KEY_LEFTALT": "ALT", "KEY_RIGHTALT": "ALT", "KEY_LEFTMETA": "META", "KEY_RIGHTMETA": "META"}


class Hotkeys(QThread):
    """Reads key presses straight from the keyboards, so it works while the game has focus.
    Needs read access to /dev/input (being in the 'input' group is enough).
    Emits the pressed key with any held modifiers, like 'SHIFT+KEY_F8', and the bare key."""

    pressed = pyqtSignal(str, str)
    problem = pyqtSignal(str)

    def run(self):
        try:
            import evdev
            from evdev import ecodes
        except ImportError:
            self.problem.emit("python-evdev isn't installed, so in-game hotkeys are off.")
            return
        devices, last_scan, held = [], 0.0, set()
        while not self.isInterruptionRequested():
            now = time.monotonic()
            if not devices or now - last_scan > 10:
                devices = self._keyboards(evdev, ecodes, devices)
                last_scan = now
                if not devices:
                    self.problem.emit("Can't read any keyboard. Add yourself to the 'input' group and log in again.")
                    self.msleep(5000)
                    continue
            try:
                ready, _, _ = select.select(devices, [], [], 0.5)
            except (OSError, ValueError):
                devices = []
                continue
            for dev in ready:
                try:
                    for ev in dev.read():
                        if ev.type != ecodes.EV_KEY:
                            continue
                        name = ecodes.KEY.get(ev.code)
                        name = name[0] if isinstance(name, list) else name
                        if not name:
                            continue
                        if name in MODIFIERS:
                            (held.add if ev.value else held.discard)(MODIFIERS[name])
                        elif ev.value == 1:
                            self.pressed.emit("+".join(sorted(held) + [name]), name)
                except OSError:
                    devices = [d for d in devices if d is not dev]

    @staticmethod
    def _keyboards(evdev, ecodes, current):
        known = {d.path for d in current}
        found = list(current)
        for path in evdev.list_devices():
            if path in known:
                continue
            try:
                dev = evdev.InputDevice(path)
            except OSError:
                continue
            keys = dev.capabilities().get(ecodes.EV_KEY, [])
            if ecodes.KEY_M in keys and ecodes.KEY_ESC in keys:
                found.append(dev)
            else:
                dev.close()
        return found


# ---------- watching the game ----------

class Vision(QThread):
    """Pulls frames of the game, finds the map, its zoom and pan, and the player pin."""

    result = pyqtSignal(dict)
    state = pyqtSignal(str, str)
    token = pyqtSignal(str)
    offset = pyqtSignal(list, list)

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.matcher = vision.MapMatcher(str(MAP_IMAGE))
        self.pins = vision.PinFilter()
        self.source = None
        self.active = False         # only work while overlay mode is on
        self.frame = None           # the map frame, in capture pixels
        self.last_detect = 0.0
        self.last_sig = None
        self.last_view = None
        self.last_rgb = None
        self.lock = threading.Lock()
        self.restart_source = True

    def open_source(self):
        if self.source:
            self.source.stop()
        cap = self.app.cfg["capture"]
        if cap["mode"] == "window":
            self.state.emit("connecting", "")
            self.source = capture.PortalCapture(
                restore_token=cap["restore_token"], on_token=self.token.emit,
                on_state=lambda s, d="": self.state.emit(s, d))
        else:
            self.source = capture.ScreenshotCapture(screen_box(game_screen(self.app.cfg)))
            self.state.emit("screenshots", "")
        self.source.start()
        self.frame = None
        self.matcher.reset()

    def run(self):
        while not self.isInterruptionRequested():
            if not self.active:
                self.msleep(150)
                continue
            if self.restart_source:   # opened on first use, so KDE only asks once overlay mode is on
                self.restart_source = False
                self.open_source()
            started = time.monotonic()
            rgb = self.source.latest(0.25)
            if rgb is None:
                continue
            res = self.analyse(rgb)
            self.result.emit(res)
            # up to 30 checks a second while the map is open, 6 while it's closed
            budget = 0.033 if res.get("open") else 0.16
            spent = time.monotonic() - started
            if spent < budget:
                self.msleep(int((budget - spent) * 1000))
        if self.source:
            self.source.stop()

    def analyse(self, rgb):
        H, W = rgb.shape[:2]
        now = time.monotonic()
        if not (self.frame and vision.frame_still_open(rgb, self.frame)):
            if now - self.last_detect < 0.4 and self.frame is None:
                return {"open": False, "size": (W, H)}
            self.last_detect = now
            found = vision.detect_map_frame(rgb)
            if found != self.frame:
                self.matcher.reset()
                self.last_sig = None
            self.frame = found
            if not found:
                return {"open": False, "size": (W, H)}
        x, y, w, h = self.frame
        with self.lock:
            self.last_rgb = rgb
        # skip the matching when the map hasn't changed since last time
        sig = rgb[y: y + h: 12, x: x + w: 12].astype(np.int16)
        if self.last_sig is not None and self.last_view and sig.shape == self.last_sig.shape \
                and np.abs(sig - self.last_sig).mean() < 1.5:
            view = self.last_view
        else:
            m = self.matcher.match(rgb, self.frame)
            view = m[:4] if m else None
            self.last_view = view
        self.last_sig = sig
        res = {"open": True, "frame": self.frame, "raw_view": view, "size": (W, H), "score": self.matcher.score}
        use = corrected(view or vision.default_view(self.frame), self.app.cfg["correction"])
        if self.app.cfg["track_position"]:
            tip = vision.find_pin(rgb[y: y + h, x: x + w])
            pos = None
            if tip is not None:
                ox, oy, mx, my = use
                pos = ((tip[0] - ox) / mx, (tip[1] - oy) / my)
                if not (-50 < pos[0] < MAP_W + 50 and -50 < pos[1] < MAP_H + 50):
                    pos = None
            res["pin"] = self.pins.add(pos)
            res["pin_seen"] = pos is not None
        res["view"] = use
        return res

    def snapshot(self):
        with self.lock:
            return None if self.last_rgb is None else self.last_rgb.copy()


# ---------- web pages ----------

class BridgePage(QWebEnginePage):
    """Passes the page's messages (sent with console.log) to Python."""

    message = pyqtSignal(str)

    def javaScriptConsoleMessage(self, level, text, line, source):
        if text.startswith("AR2"):
            self.message.emit(text)


class WebPane(QWebEngineView):
    def __init__(self, profile, mode, parent=None, transparent=False):
        super().__init__(parent)
        self.bridge = BridgePage(profile, self)
        if transparent:
            self.bridge.setBackgroundColor(Qt.GlobalColor.transparent)
        self.setPage(self.bridge)
        self._ready, self._queue = False, []
        self.bridge.message.connect(self._ready_check)
        self.load(page_url(mode))

    def _ready_check(self, text):
        if text == "AR2READY" and not self._ready:
            self._ready = True
            for code in self._queue:
                self.bridge.runJavaScript(code)
            self._queue.clear()

    def js(self, code):
        if self._ready:
            self.bridge.runJavaScript(code)
        else:
            self._queue.append(code)


class Overlay(QWidget):
    """A see-through layer over the whole game screen. Only its markers and side panel take
    clicks; everywhere else, clicks go straight through to the game."""

    def __init__(self, profile):
        flags = (Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                 | Qt.WindowType.X11BypassWindowManagerHint | Qt.WindowType.Tool)
        super().__init__(None, flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.web = WebPane(profile, "overlay", self, transparent=True)
        self.web.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.web)
        self.hits = []
        self.web.bridge.message.connect(self._message)
        self._x = None
        self.shown = None

    # --- input area through the X11 SHAPE extension (called directly, so no python-xlib
    # version differences can get in the way) ---
    def _xlib(self):
        if self._x is None:
            import ctypes
            x11 = ctypes.cdll.LoadLibrary("libX11.so.6")
            xext = ctypes.cdll.LoadLibrary("libXext.so.6")
            x11.XOpenDisplay.restype = ctypes.c_void_p
            x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
            x11.XFlush.argtypes = [ctypes.c_void_p]

            class XRectangle(ctypes.Structure):
                _fields_ = [("x", ctypes.c_short), ("y", ctypes.c_short),
                            ("width", ctypes.c_ushort), ("height", ctypes.c_ushort)]

            xext.XShapeCombineRectangles.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_int,
                                                     ctypes.c_int, ctypes.POINTER(XRectangle), ctypes.c_int,
                                                     ctypes.c_int, ctypes.c_int]
            display = x11.XOpenDisplay(None)
            if not display:
                raise OSError("can't open the X display")
            self._x = (ctypes, x11, xext, display, XRectangle)
        return self._x

    def apply_input(self):
        if not self.isVisible():
            return
        try:
            ctypes, x11, xext, display, XRectangle = self._xlib()
            dpr = self.devicePixelRatioF()
            rects = [XRectangle(int(x * dpr), int(y * dpr), max(1, int(w * dpr)), max(1, int(h * dpr)))
                     for x, y, w, h in self.hits]
            arr = (XRectangle * max(1, len(rects)))(*rects)
            SHAPE_INPUT, SHAPE_SET, UNSORTED = 2, 0, 0
            xext.XShapeCombineRectangles(display, int(self.winId()), SHAPE_INPUT, 0, 0, arr, len(rects),
                                         SHAPE_SET, UNSORTED)
            x11.XFlush(display)
        except OSError as e:
            print("Couldn't set the overlay's click area:", e, file=sys.stderr)

    def _message(self, text):
        if text.startswith("AR2HIT:"):
            self.hits = json.loads(text[7:])
            self.apply_input()

    def cover(self, screen):
        g = screen.geometry()
        if self.geometry() != g:
            self.setGeometry(g)
        if not self.isVisible():
            self.hits = []
            self.show()
            self.apply_input()

    def set_shown(self, on):
        if on != self.shown:
            self.shown = on
            self.web.js(f"ar2SetShown({'true' if on else 'false'})")
            if not on:
                self.hits = []
                self.apply_input()


# ---------- fine-tuning ----------

class FineTune(QWidget):
    """Full-screen view of a frame of the game's map, with our map laid on top to line up."""

    saved = pyqtSignal(list)

    HELP = ("Drag our map to move it. Drag a corner to resize (hold Shift to keep its shape).\n"
            "Scroll to scale. Arrow keys nudge by 1 px (Shift: 10 px), Alt+arrows stretch.\n"
            "D: difference view   [ ]: see-through   R: reset to the automatic match\n"
            "Enter: save   Esc: cancel")

    def __init__(self, shot, screen, rect, auto_rect):
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setWindowTitle("AR2 Key Map: fine-tune")
        self.shot = shot
        self.map = QImage(str(MAP_IMAGE))
        self.rect_img = QRectF(*rect)          # in screenshot pixels
        self.auto_rect = QRectF(*auto_rect)
        self.opacity, self.difference = 0.5, False
        self.handle = self.grab_offset = None
        self.setGeometry(screen.geometry())

    # screenshot pixels <-> widget pixels
    def _k(self):
        return min(self.width() / self.shot.width(), self.height() / self.shot.height())

    def to_w(self, r):
        k = self._k()
        return QRectF(r.x() * k, r.y() * k, r.width() * k, r.height() * k)

    def to_img(self, p):
        k = self._k()
        return p / k

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(0, 0, 0))
        p.drawImage(self.to_w(QRectF(0, 0, self.shot.width(), self.shot.height())), self.shot)
        r = self.to_w(self.rect_img)
        p.save()
        if self.difference:
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Difference)
        else:
            p.setOpacity(self.opacity)
        p.drawImage(r, self.map)
        p.restore()
        p.setPen(QPen(QColor("#f3b43f"), 2))
        p.drawRect(r)
        p.setBrush(QColor("#f3b43f"))
        for c in self.corners(r):
            p.drawRect(QRectF(c.x() - 6, c.y() - 6, 12, 12))
        box = QRectF(20, 20, 640, 118)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(17, 22, 26, 235))
        p.drawRoundedRect(box, 10, 10)
        p.setPen(QColor("#e7eae4"))
        f = QFont()
        f.setPointSize(10)
        p.setFont(f)
        p.drawText(box.adjusted(14, 10, -14, -10), Qt.TextFlag.TextWordWrap, self.HELP)

    @staticmethod
    def corners(r):
        return [r.topLeft(), r.topRight(), r.bottomLeft(), r.bottomRight()]

    def mousePressEvent(self, e):
        pos = self.to_img(e.position())
        tol = 12 / self._k()
        for i, c in enumerate(self.corners(self.rect_img)):
            if abs(c.x() - pos.x()) < tol and abs(c.y() - pos.y()) < tol:
                self.handle = i
                return
        if self.rect_img.contains(pos):
            self.grab_offset = pos - self.rect_img.topLeft()

    def mouseMoveEvent(self, e):
        pos = self.to_img(e.position())
        if self.handle is not None:
            fixed = self.corners(self.rect_img)[3 - self.handle]
            new = QRectF(fixed, pos).normalized()
            if e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                aspect = self.rect_img.width() / self.rect_img.height()
                w = max(new.width(), new.height() * aspect)
                new.setWidth(w)
                new.setHeight(w / aspect)
                if pos.x() < fixed.x():
                    new.moveRight(fixed.x())
                if pos.y() < fixed.y():
                    new.moveBottom(fixed.y())
            if new.width() > 40 and new.height() > 40:
                self.rect_img = new
        elif self.grab_offset is not None:
            self.rect_img.moveTopLeft(pos - self.grab_offset)
        self.update()

    def mouseReleaseEvent(self, _):
        self.handle = self.grab_offset = None

    def wheelEvent(self, e):
        k = 1.0 + 0.0015 * e.angleDelta().y()
        pos, r = self.to_img(e.position()), self.rect_img
        mods = e.modifiers()
        kx = k if not mods & Qt.KeyboardModifier.ShiftModifier else 1.0
        ky = k if not mods & Qt.KeyboardModifier.ControlModifier else 1.0
        self.rect_img = QRectF(pos.x() - (pos.x() - r.x()) * kx, pos.y() - (pos.y() - r.y()) * ky,
                               r.width() * kx, r.height() * ky)
        self.update()

    def keyPressEvent(self, e):
        step = 10 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        stretch = bool(e.modifiers() & Qt.KeyboardModifier.AltModifier)
        k = e.key()
        moves = {Qt.Key.Key_Left: (-step, 0), Qt.Key.Key_Right: (step, 0), Qt.Key.Key_Up: (0, -step),
                 Qt.Key.Key_Down: (0, step)}
        if k in moves:
            dx, dy = moves[k]
            if stretch:
                self.rect_img.setWidth(self.rect_img.width() + dx)
                self.rect_img.setHeight(self.rect_img.height() + dy)
            else:
                self.rect_img.translate(dx, dy)
        elif k == Qt.Key.Key_D:
            self.difference = not self.difference
        elif k == Qt.Key.Key_BracketLeft:
            self.opacity = max(0.1, self.opacity - 0.1)
        elif k == Qt.Key.Key_BracketRight:
            self.opacity = min(1.0, self.opacity + 0.1)
        elif k == Qt.Key.Key_R:
            self.rect_img = QRectF(self.auto_rect)
        elif k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            r = self.rect_img
            self.saved.emit([r.x(), r.y(), r.width(), r.height()])
            self.close()
        elif k == Qt.Key.Key_Escape:
            self.close()
        self.update()


# ---------- settings ----------

class Settings(QDialog):
    def __init__(self, app):
        super().__init__(app.window)
        self.app = app
        self.setWindowTitle("AR2 Key Map settings")
        cfg = app.cfg
        layout = QVBoxLayout(self)

        keys = QGroupBox("Hotkeys (work while the game has focus)")
        form = QFormLayout(keys)
        self.key_buttons = {}
        for name, label in (("overlay_mode", "Overlay mode on/off"), ("fine_tune", "Fine-tune the overlay"),
                            ("map", "Game's map key (screenshot mode only)")):
            b = QPushButton(pretty(cfg["keys"][name]))
            b.clicked.connect(lambda _c, n=name, btn=b: self.record(n, btn))
            self.key_buttons[name] = b
            form.addRow(label, b)
        layout.addWidget(keys)

        cap = QGroupBox("Watching the game")
        cform = QFormLayout(cap)
        self.use_window = QCheckBox("Capture the game window (fast, follows zoom live)")
        self.use_window.setChecked(cfg["capture"]["mode"] == "window")
        cform.addRow(self.use_window)
        repick = QPushButton("Choose the game window again…")
        repick.clicked.connect(self.repick)
        cform.addRow(repick)
        self.track = QCheckBox("Find my position from the player pin")
        self.track.setChecked(cfg["track_position"])
        cform.addRow(self.track)
        layout.addWidget(cap)

        ov = QGroupBox("Overlay")
        oform = QFormLayout(ov)
        self.scale = QDoubleSpinBox()
        self.scale.setRange(0.6, 2.0)
        self.scale.setSingleStep(0.1)
        self.scale.setValue(cfg["overlay"]["marker_scale"])
        oform.addRow("Marker size", self.scale)
        self.panel = QCheckBox("Show the side panel next to the map")
        self.panel.setChecked(cfg["overlay"]["panel"])
        oform.addRow(self.panel)
        self.picture = QCheckBox("Show our map picture under the markers (to check the fit)")
        self.picture.setChecked(cfg["overlay"]["show_picture"])
        oform.addRow(self.picture)
        reset = QPushButton("Clear fine-tuning")
        reset.clicked.connect(lambda: (cfg.update(correction=None), save_config(cfg), reset.setText("Fine-tuning cleared")))
        oform.addRow(reset)
        layout.addWidget(ov)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def record(self, name, button):
        button.setText("Press a key… (Esc cancels)")

        def got(combo):
            if not combo.endswith("KEY_ESC"):
                self.app.cfg["keys"][name] = combo
            button.setText(pretty(self.app.cfg["keys"][name]))
        self.app.recorder = got

    def repick(self):
        self.app.cfg["capture"].update(mode="window", restore_token=None, window_offset=None, window_size=None)
        self.use_window.setChecked(True)
        save_config(self.app.cfg)
        self.app.restart_capture()

    def save(self):
        cfg = self.app.cfg
        mode = "window" if self.use_window.isChecked() else "screenshots"
        restart = mode != cfg["capture"]["mode"]
        cfg["capture"]["mode"] = mode
        cfg["track_position"] = self.track.isChecked()
        cfg["overlay"].update(marker_scale=round(self.scale.value(), 2), panel=self.panel.isChecked(),
                              show_picture=self.picture.isChecked())
        save_config(cfg)
        self.app.apply_overlay_style()
        self.app.window.update_labels()
        if restart:
            self.app.restart_capture()
        self.accept()


# ---------- main window and app logic ----------

class MainWindow(QMainWindow):
    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setWindowTitle("AR2 Key Map")
        self.resize(1400, 900)
        self.web = WebPane(app.profile, "app", self)
        self.setCentralWidget(self.web)

        tb = self.addToolBar("Overlay")
        tb.setMovable(False)
        self.act_overlay = QAction(self, checkable=True)
        self.act_overlay.setChecked(app.cfg["overlay_mode"])
        self.act_overlay.toggled.connect(app.set_overlay_mode)
        tb.addAction(self.act_overlay)
        self.act_fine = QAction(self)
        self.act_fine.triggered.connect(app.start_fine_tune)
        tb.addAction(self.act_fine)
        self.act_settings = QAction("Settings…", self)
        self.act_settings.triggered.connect(lambda: Settings(app).exec())
        tb.addAction(self.act_settings)
        self.update_labels()

        self.status = QLabel()
        self.position = QLabel()
        self.statusBar().addWidget(self.status, 1)
        self.statusBar().addPermanentWidget(self.position)

    def update_labels(self):
        keys = self.app.cfg["keys"]
        self.act_overlay.setText(f"Overlay mode ({pretty(keys['overlay_mode'])})")
        self.act_fine.setText(f"Fine-tune… ({pretty(keys['fine_tune'])})")

    def closeEvent(self, e):
        self.app.quit()
        e.accept()


class App(QObject):
    def __init__(self, qapp):
        super().__init__()
        self.qapp = qapp
        self.first_time = not CONFIG_FILE.exists()
        self.cfg = load_config()
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.profile = QWebEngineProfile("ar2-keymap", self)
        self.profile.setPersistentStoragePath(str(DATA_DIR / "web"))
        self.recorder = None
        self.chat_open = False
        self.manual_shown = False
        self.capture_state = ""
        self.last = {}
        self.sent_player = None
        self.sent_player_main = (None, 0.0)
        self.fine = None
        self.aligning = False

        self.overlay = Overlay(self.profile)
        self.overlay.web.bridge.message.connect(self.on_overlay_message)
        self.window = MainWindow(self)
        self.window.web.bridge.message.connect(self.on_page_message)
        self.apply_overlay_style()

        self.vision = Vision(self)
        self.vision.result.connect(self.on_vision)
        self.vision.state.connect(self.on_capture_state)
        self.vision.token.connect(self.on_token)
        self.vision.start()

        self.hotkeys = Hotkeys()
        self.hotkeys.pressed.connect(self.on_key)
        self.hotkeys.problem.connect(self.window.status.setText)
        self.hotkeys.start()

        self.window.show()
        self.set_overlay_mode(self.cfg["overlay_mode"])
        if self.first_time:
            QTimer.singleShot(700, self.first_run)

    # --- the two pages ---
    def on_page_message(self, text):
        if text.startswith("AR2STATE:"):
            self.overlay.web.js(f"ar2Apply({text[9:]})")

    def on_overlay_message(self, text):
        if text.startswith("AR2PICK:"):
            self.window.web.js(f"ar2Pick({text[8:]})")

    def apply_overlay_style(self):
        o = self.cfg["overlay"]
        self.overlay.web.js(f"ar2SetStyle({json.dumps({'markerScale': o['marker_scale'], 'panel': o['panel']})})")
        self.overlay.web.js(f"ar2SetImage({0.45 if o['show_picture'] else 0})")

    # --- hotkeys ---
    def on_key(self, combo, key):
        if self.recorder:
            rec, self.recorder = self.recorder, None
            rec(combo)
            return
        keys = self.cfg["keys"]
        if combo == keys["overlay_mode"]:
            self.window.act_overlay.toggle()
        elif combo == keys["fine_tune"]:
            if self.fine is None:
                self.start_fine_tune()
        elif key == "KEY_SLASH":
            self.chat_open = True                  # Roblox chat: typing shouldn't toggle anything
        elif key in ("KEY_ENTER", "KEY_KPENTER", "KEY_ESC"):
            self.chat_open = False
            if key == "KEY_ESC" and self.manual_shown:
                self.manual_shown = False
                self.update_activity()
                self.overlay.set_shown(False)
        elif key == keys["map"].split("+")[-1] and not self.chat_open and self.cfg["capture"]["mode"] != "window":
            self.manual_shown = not self.manual_shown   # screenshot mode can't see the map open fast enough
            self.update_activity()
            if self.cfg["overlay_mode"]:
                self.overlay.set_shown(self.manual_shown)

    # --- overlay mode and capture ---
    def set_overlay_mode(self, on):
        self.cfg["overlay_mode"] = on
        save_config(self.cfg)
        if on and self.capture_state == "ended":   # the game window closed since last time
            self.vision.restart_source = True
        self.update_activity()
        if on:
            self.overlay.cover(game_screen(self.cfg))
            self.overlay.set_shown(False)
        else:
            self.overlay.set_shown(False)
            self.overlay.hide()
        self.refresh_status()

    def update_activity(self):
        # screenshots are slow and heavy, so in that mode only take them while the overlay is up
        window_mode = self.cfg["capture"]["mode"] == "window"
        self.vision.active = self.cfg["overlay_mode"] and (window_mode or self.manual_shown)

    def restart_capture(self):
        self.vision.restart_source = True
        self.update_activity()

    def on_token(self, token):
        self.cfg["capture"]["restore_token"] = token
        save_config(self.cfg)

    def on_capture_state(self, state, detail):
        self.capture_state = state
        if state in ("failed", "cancelled") and self.cfg["capture"]["mode"] == "window":
            # fall back to screenshots so the overlay still works
            self.cfg["capture"]["mode"] = "screenshots"
            save_config(self.cfg)
            self.restart_capture()
            QMessageBox.warning(self.window, "Window capture unavailable",
                                f"Couldn't capture the game window ({detail or state}).\n\n"
                                "Switched to screenshots, which are slower: press M in game to show the overlay. "
                                "You can try window capture again in Settings.")
        self.refresh_status()

    # --- results from the vision thread ---
    def on_vision(self, res):
        self.last = res
        if not self.cfg["overlay_mode"]:
            return
        screen = game_screen(self.cfg)
        if res.get("open") and self.cfg["capture"]["mode"] == "window":
            if not self.locate_window(res, screen):
                return
        shown = res.get("open", False) if self.cfg["capture"]["mode"] == "window" else self.manual_shown
        if res.get("open"):
            off = self.window_offset(res, screen)
            dpr = screen.devicePixelRatio()
            fx, fy, fw, fh = res["frame"]
            ox, oy, mx, my = res["view"]
            view = {"fx": (fx + off[0]) / dpr, "fy": (fy + off[1]) / dpr, "fw": fw / dpr, "fh": fh / dpr,
                    "ox": ox / dpr, "oy": oy / dpr, "mx": mx / dpr, "my": my / dpr}
            self.overlay.web.js(f"ar2SetView({json.dumps(view)})")
        self.overlay.cover(screen)
        self.overlay.set_shown(shown and res.get("open", False))
        pin = res.get("pin")
        if pin and res.get("open"):
            self.send_player(pin)
        self.refresh_status()

    def window_offset(self, res, screen):
        cap = self.cfg["capture"]
        box = screen_box(screen)
        if self.cfg["capture"]["mode"] != "window" or tuple(res["size"]) == (box[2], box[3]):
            return (0, 0)
        return cap["window_offset"] or (0, 0)

    def locate_window(self, res, screen):
        """A windowed game: find where its window sits on screen, once, with a screenshot."""
        cap, box = self.cfg["capture"], screen_box(screen)
        size = list(res["size"])
        if size == [box[2], box[3]] or (cap["window_offset"] and cap["window_size"] == size):
            return True
        if self.aligning:
            return False
        self.aligning = True
        shot = capture.grab_screenshot(Path("/tmp") / f"ar2-keymap-align-{os.getpid()}.png", box)
        self.aligning = False
        found = vision.detect_map_frame(shot) if shot is not None else None
        if not found:
            return False
        fx, fy = res["frame"][:2]
        cap.update(window_offset=[found[0] - fx, found[1] - fy], window_size=size)
        save_config(self.cfg)
        return True

    def send_player(self, pin):
        x, y = pin
        if self.sent_player is None or np.hypot(x - self.sent_player[0], y - self.sent_player[1]) > 2:
            self.sent_player = (x, y)
            self.overlay.web.js(f"ar2SetPlayer({x:.0f},{y:.0f})")
        # the main window redraws its route planner on each update, so tell it less often
        last, at = self.sent_player_main
        now = time.monotonic()
        if last is None or (np.hypot(x - last[0], y - last[1]) > 20 and now - at > 1.0):
            self.sent_player_main = ((x, y), now)
            self.window.web.js(f"ar2SetPlayer({x:.0f},{y:.0f})")

    # --- fine-tuning ---
    def first_run(self):
        QMessageBox.information(self.window, "Set up the overlay",
            "The overlay finds the game's map by itself and follows its zoom.\n\n"
            f"1. Turn on overlay mode (toolbar or {pretty(self.cfg['keys']['overlay_mode'])}).\n"
            "2. KDE asks which window to share: pick the Sober / Roblox window. It remembers this.\n"
            "3. Open the map in game (M). The markers appear on it.\n\n"
            f"If they're slightly off, open the map and press {pretty(self.cfg['keys']['fine_tune'])} to fine-tune.")

    def start_fine_tune(self):
        res = self.last
        screen = game_screen(self.cfg)
        rgb = self.vision.snapshot() if res.get("open") else None
        if rgb is None:
            rgb = capture.grab_screenshot(Path("/tmp") / f"ar2-keymap-fine-{os.getpid()}.png", screen_box(screen))
            if rgb is None:
                self.window.status.setText("Couldn't get a picture of the game. Is Spectacle installed?")
                return
            frame = vision.detect_map_frame(rgb)
            raw = vision.MapMatcher(str(MAP_IMAGE)).match(rgb, frame) if frame else None
            raw = raw[:4] if raw else None
        else:
            frame, raw = res["frame"], res.get("raw_view")
        if not frame:
            self.window.status.setText("Open the map in game first, then fine-tune.")
            return
        base = raw or vision.default_view(frame)
        use = corrected(base, self.cfg["correction"])

        def rect(v):
            return [frame[0] + v[0], frame[1] + v[1], MAP_W * v[2], MAP_H * v[3]]

        h, w = rgb.shape[:2]
        img = QImage(np.ascontiguousarray(rgb).data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.fine = FineTune(img, screen, rect(use), rect(base))

        def saved(r):
            ox, oy, mx, my = base
            nmx, nmy = r[2] / MAP_W, r[3] / MAP_H
            self.cfg["correction"] = [round((r[0] - frame[0] - ox) / mx, 3), round((r[1] - frame[1] - oy) / my, 3),
                                      round(nmx / mx, 5), round(nmy / my, 5)]
            save_config(self.cfg)
            self.window.status.setText("Fine-tuning saved.")

        self.fine.saved.connect(saved)
        self.fine.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.fine.destroyed.connect(lambda: setattr(self, "fine", None))
        self.fine.showFullScreen()
        self.fine.raise_()
        self.fine.activateWindow()

    # --- status ---
    def refresh_status(self):
        keys, res = self.cfg["keys"], self.last
        window_mode = self.cfg["capture"]["mode"] == "window"
        if not self.cfg["overlay_mode"]:
            text = f"Overlay mode is off. Press {pretty(keys['overlay_mode'])} or the toolbar button to turn it on."
        elif window_mode and self.capture_state == "connecting":
            text = "Waiting for you to pick the game window in KDE's sharing dialog…"
        elif window_mode and self.capture_state == "ended":
            text = "The game window closed. Turn overlay mode off and on again once the game is back."
        elif window_mode and not res.get("open"):
            text = "Watching the game window. Open the map in game (M) to see the overlay."
        elif window_mode:
            zoom = res["view"][2] / vision.default_view(res["frame"])[2]
            match = "following the map" if res.get("raw_view") else "couldn't match the map, using the default fit"
            text = f"Overlay on: {match} (zoom {zoom:.1f}x)."
        else:
            text = f"Screenshot mode: press {pretty(keys['map'])} in game to show or hide the overlay."
        self.window.status.setText(text)
        pin = res.get("pin") if self.cfg["track_position"] else None
        self.window.position.setText(f"You: {pin[0]:.0f}, {pin[1]:.0f}" if pin else "")

    def quit(self):
        self.hotkeys.requestInterruption()
        self.vision.requestInterruption()
        self.hotkeys.wait(1500)
        self.vision.wait(2000)
        self.overlay.close()
        self.qapp.quit()


def main():
    missing = [p.name for p in (PAGE, MAP_IMAGE, HERE / "vision.py", HERE / "capture.py") if not p.exists()]
    if missing:
        sys.exit(f"Missing {', '.join(missing)}. Keep them in the same folder as this script.")
    qapp = QApplication(sys.argv)
    qapp.setApplicationName("AR2 Key Map")
    qapp.setDesktopFileName("ar2-keymap")
    app = App(qapp)  # noqa: F841 (keeps the app alive)
    sys.exit(qapp.exec())


if __name__ == "__main__":
    main()
