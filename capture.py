"""Getting frames of the game.

PortalCapture streams the game window through the desktop's screencast portal (PipeWire).
It's fast, it only sees the game (not our overlay), and after the first time KDE remembers
which window you picked. ScreenshotCapture is the slow fallback that uses Spectacle.
"""

import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gio, GLib, Gst  # noqa: E402

Gst.init(None)

PORTAL = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
SCREENCAST = "org.freedesktop.portal.ScreenCast"


class PortalCapture:
    """Streams one window (or monitor) through org.freedesktop.portal.ScreenCast."""

    WINDOW, MONITOR = 2, 1

    def __init__(self, restore_token=None, on_token=None, on_state=None, source=WINDOW):
        self.restore_token = restore_token
        self.on_token = on_token or (lambda token: None)
        self.on_state = on_state or (lambda state, detail="": None)
        self.source = source
        self.pipeline = self.sink = None
        self.loop = None
        self.counter = 0
        self.size = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    # --- public ---
    def start(self):
        self.thread.start()

    def stop(self):
        if self.pipeline:
            self.pipeline.set_state(Gst.State.NULL)
        if self.loop:
            self.loop.quit()

    def latest(self, timeout=0.25):
        """The newest frame as an RGB numpy array, or None."""
        sink = self.sink
        if sink is None:
            time.sleep(timeout)
            return None
        sample = sink.emit("try-pull-sample", int(timeout * Gst.SECOND))
        if sample is None:
            return None
        s = sample.get_caps().get_structure(0)
        w, h = s.get_value("width"), s.get_value("height")
        buf = sample.get_buffer()
        ok, info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return None
        try:
            stride = len(info.data) // h
            arr = np.frombuffer(info.data, np.uint8).reshape(h, stride)[:, : w * 4].reshape(h, w, 4)
            rgb = arr[..., [2, 1, 0]].copy()   # BGRx to RGB
        finally:
            buf.unmap(info)
        self.size = (w, h)
        return rgb

    # --- portal handshake, run on our own GLib loop ---
    def _run(self):
        ctx = GLib.MainContext.new()
        ctx.push_thread_default()
        self.loop = GLib.MainLoop.new(ctx, False)
        try:
            self.bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            self.sender = self.bus.get_unique_name()[1:].replace(".", "_")
            self._create_session()
            self.loop.run()
        except GLib.Error as e:
            self.on_state("failed", e.message)

    def _request(self, method, make_params, on_done):
        self.counter += 1
        token = f"ar2km_{os.getpid()}_{self.counter}"
        path = f"/org/freedesktop/portal/desktop/request/{self.sender}/{token}"
        sub = []

        def on_response(conn, _sender, _path, _iface, _signal, params, *_):
            conn.signal_unsubscribe(sub[0])
            code, results = params.unpack()
            if code != 0:
                self.on_state("cancelled" if code == 1 else "failed", f"{method} was refused")
                self.loop.quit()
                return
            on_done(results)

        # subscribe before calling, so a quick answer can't be missed
        sub.append(self.bus.signal_subscribe(None, "org.freedesktop.portal.Request", "Response", path,
                                             None, Gio.DBusSignalFlags.NONE, on_response))
        self.bus.call_sync(PORTAL, PORTAL_PATH, SCREENCAST, method, make_params(token), None,
                           Gio.DBusCallFlags.NONE, -1, None)

    def _create_session(self):
        def params(token):
            return GLib.Variant("(a{sv})", ({"handle_token": GLib.Variant("s", token),
                                             "session_handle_token": GLib.Variant("s", "ar2km_session")},))
        self._request("CreateSession", params, self._select_sources)

    def _select_sources(self, results):
        self.session = results["session_handle"]
        modes = self._prop("AvailableCursorModes", 1)
        opts = {"types": GLib.Variant("u", self.source), "multiple": GLib.Variant("b", False),
                "cursor_mode": GLib.Variant("u", 1 if modes & 1 else 2), "persist_mode": GLib.Variant("u", 2)}
        if self.restore_token:
            opts["restore_token"] = GLib.Variant("s", self.restore_token)

        def params(token):
            return GLib.Variant("(oa{sv})", (self.session, {**opts, "handle_token": GLib.Variant("s", token)}))
        self._request("SelectSources", params, self._start)

    def _start(self, _results):
        def params(token):
            return GLib.Variant("(osa{sv})", (self.session, "", {"handle_token": GLib.Variant("s", token)}))
        self._request("Start", params, self._open_stream)

    def _open_stream(self, results):
        streams = results.get("streams") or []
        if not streams:
            self.on_state("failed", "No window was shared")
            self.loop.quit()
            return
        if results.get("restore_token"):
            self.on_token(results["restore_token"])
        node = streams[0][0]
        ret, fds = self.bus.call_with_unix_fd_list_sync(
            PORTAL, PORTAL_PATH, SCREENCAST, "OpenPipeWireRemote",
            GLib.Variant("(oa{sv})", (self.session, {})), GLib.VariantType("(h)"),
            Gio.DBusCallFlags.NONE, -1, None, None)
        fd = fds.get(ret.unpack()[0])
        desc = (f"pipewiresrc fd={fd} path={node} do-timestamp=true keepalive-time=500 resend-last=true "
                "! videoconvert ! video/x-raw,format=BGRx "
                "! appsink name=sink max-buffers=1 drop=true sync=false")
        try:
            self.pipeline = Gst.parse_launch(desc)
        except GLib.Error as e:
            self.on_state("failed", e.message)
            return
        self.pipeline.set_state(Gst.State.PLAYING)
        self.sink = self.pipeline.get_by_name("sink")
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message::error", lambda _b, m: self.on_state("failed", m.parse_error()[0].message))
        bus.connect("message::eos", lambda *_: self.on_state("ended", "The shared window closed"))
        self.on_state("streaming")

    def _prop(self, name, default):
        try:
            v = self.bus.call_sync(PORTAL, PORTAL_PATH, "org.freedesktop.DBus.Properties", "Get",
                                   GLib.Variant("(ss)", (SCREENCAST, name)), None,
                                   Gio.DBusCallFlags.NONE, -1, None)
            return v.unpack()[0]
        except GLib.Error:
            return default


class ScreenshotCapture:
    """Slow fallback: a Spectacle screenshot per frame (about half a second each)."""

    def __init__(self, crop_box=None):
        self.crop_box = crop_box   # (x, y, w, h) of the game screen inside the desktop image
        self.size = None
        self.path = Path(tempfile.gettempdir()) / f"ar2-keymap-shot-{os.getpid()}.png"

    def start(self):
        pass

    def stop(self):
        self.path.unlink(missing_ok=True)

    def latest(self, timeout=None):
        return grab_screenshot(self.path, self.crop_box, self)


def grab_screenshot(path, crop_box=None, holder=None):
    """One Spectacle screenshot as an RGB array (cut to crop_box), or None."""
    try:
        subprocess.run(["spectacle", "-b", "-n", "-f", "-o", str(path)], timeout=8,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        img = Image.open(path).convert("RGB")
    except (OSError, subprocess.SubprocessError):
        return None
    finally:
        Path(path).unlink(missing_ok=True)
    if crop_box:
        x, y, w, h = crop_box
        img = img.crop((x, y, x + w, y + h))
    if holder is not None:
        holder.size = img.size
    return np.asarray(img)
