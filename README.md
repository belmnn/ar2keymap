# AR2 Key Map

Every Apocalypse Rising 2 key, where it spawns and the door it opens, plus the wiki's
loot spots, with photos from the community. Open `index.html` in a browser (or the
GitHub Pages site) for the web map. `editor/` is a drag-and-drop tool for fixing spot
positions; it produces a code with the changes.

## Linux desktop app

The Apocalypse Rising 2 key map and route planner as a desktop app, with an overlay
that lays the key markers (or your planned route) over the game's own map. The overlay
follows the game map's zoom and pan, finds your player pin, and you can click its
markers and side panel. Clicks anywhere else go straight through to the game.

## Run it

```bash
python3 ar2keymap.py
```

Keep these together in one folder: `ar2keymap.py`, `vision.py`, `capture.py`,
`index.html`, `map.webp` and the `pics` folder (spot and key photos). To add the app to your launcher, run
`sh install-desktop-entry.sh`.

Needs PyQt6 with WebEngine, numpy, Pillow, python-evdev, GStreamer with the PipeWire
plugin, and Spectacle (all already on this machine). For in-game hotkeys your user must
be in the `input` group (it is).

## Setup

1. Start the app and turn on **Overlay mode** (toolbar button or **F8**).
2. KDE asks which window to share: pick the Sober / Roblox window. KDE remembers it, so
   this only happens once. (To pick again: Settings → Choose the game window again.)
3. Open the map in game with **M**. The markers appear on it by themselves.

There is no calibration step any more: the app finds the map's frame and works out the
zoom and pan by matching the game's map picture against ours. If the markers ever sit a
little off, open the map and press **Shift+F8** to fine-tune (drag, resize or nudge our
map onto the game's, then press Enter). Settings → Clear fine-tuning undoes it.

## Using it

| Key | What it does |
| --- | --- |
| **F8** | Overlay mode on or off |
| **Shift+F8** | Fine-tune the overlay (needs the game's map open) |
| **M** | Only in screenshot mode: show or hide the overlay with the game's map |

All hotkeys can be changed in Settings (click a hotkey, then press the new key).

- **Following the map:** zoom and drag the game's map as usual; the overlay follows
  up to 30 times a second and eases between updates.
- **Clicking:** click a marker or a key in the side panel to trace that key; click it
  again or **Keys** to go back. **Route** shows the route from the Routes tab. Hover a
  marker to see what it is. The main window and the overlay stay in sync.
- **Locations:** the Locations tab (and **Spots** in the overlay's side panel) has
  everything from the AR2 wiki's interactive maps: places, random events, weapon cases,
  attachments, utilities and cosmetics, 844 spots. Tick a whole group or open it (▶)
  to pick single kinds, search for an item, and untick **Key markers** to see only the
  spots. Markers show a picture of the item, case or event (untick **Item pictures**
  for plain shapes). Click a spot for its details and the wiki's photo of it. What you
  tick shows in both windows and is remembered.
- **Your position:** the blue "You" dot follows the game's orange pin. In the Route
  planner, choose **My position (from the game)** as the start and the route follows you.
- **Settings:** marker size, side panel on or off, showing our map picture under the
  markers (handy for checking the fit), position tracking, and hotkeys.

## Good to know

- The app captures only the game window through KDE's screen sharing, so it never sees
  its own overlay. If sharing doesn't work it falls back to Spectacle screenshots: slower
  (about one update a second), and then you press M to show the overlay.
- The app runs on XWayland so the overlay can sit above a fullscreen game. If the overlay
  ever ends up behind the game, switch the game to borderless windowed mode.
- If the game runs in a window rather than fullscreen, the app takes one screenshot the
  first time you open the map to find where the window is. Move the window and it'll
  look again the next time the window size changes; otherwise re-pick the window.
- The app only reads key presses and the game's picture. It doesn't touch the game or
  Sober.
