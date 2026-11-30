"""Penpot (the open-source design tool, self-hosted) as a DesignGym real app: skin "penpot", a web app the env's own
browser opens (registry kind "web").

    backend.py   one episode = one Penpot file with a board ("Design") the size of the canvas and the task's images
                 in its library; on submit the board is read back as a DesignDoc and scored by the same reward
    client.py    a small client for Penpot's RPC API (signs in as a test profile it registers itself)
    web.py       the registry's side: `penpot_backend()` (local or Daytona) and `prepare_daytona()`
    daytona.py   Penpot in a Docker-in-Docker Daytona sandbox (docker-compose.yaml), shared by every episode
    docker-compose.yaml   self-hosted Penpot, trimmed from upstream (docker-compose.upstream.yaml)

Run it locally (docker compose, see docker-compose.yaml; DESIGN_CANVAS_PENPOT_URL, default http://localhost:9011) or
let the env server run it on Daytona (DESIGN_CANVAS_APPS=daytona and DAYTONA_API_KEY).
"""

from __future__ import annotations

try:
    from ...core.prompts import _FILES_WORKSPACE
except ImportError:  # the env folder run as the top level (server/app.py in the folder)
    from core.prompts import _FILES_WORKSPACE

READY = "[class*=viewport]"  # CSS selector once the editor has loaded

PROMPT = (
    "You operate Penpot, a real design app, through screenshots, with the mouse and keyboard. {coords} Work inside "
    "the board named Design, which is the {width}x{height} canvas; anything outside it is not scored. The task's "
    "images are already in this file's library: open the Assets tab in the left sidebar and drag an image from "
    "Images onto the board (each is named after its asset id). Text is added with the text tool; position, size, "
    "rotation, fill, font, size and colour can be typed into the Design panel on the right. Double-click text to "
    "edit it; Escape finishes editing. Text wraps inside a fixed-width box. Ctrl+Z undoes. Read the screen rather "
    "than assuming where controls are.")
FINISH = ("When the design is finished call the submit tool; that hands in the Design board. You have at most "
          "{max_steps} actions (clicks, drags, typing, keys); screenshots are free.")
# On a lived-in computer (core.workspace) the pictures are files to bring in through the browser's file window, as
# in the desktop apps, instead of a library made for the episode.
PROMPT_WORKSPACE = (
    "You operate Penpot, a real design app, in a web browser, through screenshots, with the mouse and keyboard. "
    "{coords} Work inside the board named Design, which is the {width}x{height} canvas; anything outside it is not "
    "scored. " + _FILES_WORKSPACE + " use the Image tool (shift+K, or its button in the toolbar), which opens the "
    "computer's file window; Penpot places the picture in the middle of the view at its own size, selected. Text is "
    "added with the text tool; position, size, rotation, fill, font, size and colour can be typed into the Design "
    "panel on the right (unlock a picture's ratio to type its width and height separately). Double-click text to "
    "edit it; Escape finishes editing. Text wraps inside a fixed-width box. Ctrl+Z undoes. Read the screen rather "
    "than assuming where controls are.")
FINISH_WORKSPACE = (
    "Penpot saves as you go. When the design is finished, export the Design board as a PNG (Export in the Design "
    "panel, with the board selected), then call the submit tool; that hands in the Design board. You have at most "
    "{max_steps} actions (clicks, drags, typing, keys); screenshots are free.")
