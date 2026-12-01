"""The /web playground: pick a design, work on it through any surface, score it.

Same shape as the other FineEnvs playgrounds (task controls on the left, the
action and the score on the right), with one addition: the real editor is
embedded, live-synced to the episode, so whatever you do in the Tool call, HTML
or Expert tabs appears on the canvas as it happens, and whatever you drag in the
editor shows up in the trajectory.

Every button here goes through the same `DesignCanvasEnvironment` a trainer
talks to, via `CallToolAction`, so the playground exercises the real MCP path.
"""

from __future__ import annotations

import base64
import io
import json
import random
import threading
from collections import OrderedDict

import gradio as gr
from openenv.core.env_server.mcp_types import CallToolAction, ListToolsAction
from PIL import Image

try:
    from ..core import expert
    from ..core.pack import TaskPack
    from ..core.score import CONFIGS
    from ..realapps import available as apps_available
    from ..realapps import status as apps_status
    from .environment import DesignCanvasEnvironment
    from .episodes import REAL_SKINS, SKIN_INFO, STORE
except ImportError:
    from core import expert
    from core.pack import TaskPack
    from core.score import CONFIGS
    from realapps import available as apps_available
    from realapps import status as apps_status
    from server.environment import DesignCanvasEnvironment
    from server.episodes import REAL_SKINS, SKIN_INFO, STORE

SIM_CHOICES = [(f"{name} ({kind})", sid) for sid, (name, kind) in SKIN_INFO.items()]
SKIN_CHOICES = SIM_CHOICES + [(f"{name} (real app)", sid) for sid, (name, _) in REAL_SKINS.items()]


def skin_choices(surface: str) -> list:
    """The editors a surface can use: real apps only on computer use (the env rejects them elsewhere), and marked
    when this server cannot reach them."""
    if surface != "gui":
        return SIM_CHOICES
    ok, _ = apps_available()
    # an app this server cannot reach is not offered at all, rather than failing on Load
    return SIM_CHOICES + ([(f"{name} (real app)", sid) for sid, (name, _) in REAL_SKINS.items()] if ok else [])
MODE_CHOICES = [("Recreate from reference", "reference"), ("Build from brief", "description")]
SURFACE_CHOICES = [("Tool calls", "tools"), ("HTML", "html"), ("Computer use", "gui")]
CLICK_CHOICES = [("Click", "left_click"), ("Double-click", "double_click"), ("Right-click", "right_click")]

INTRO = """
Recreate a real graphic design from its parts. Each task is a design
template taken apart into its pre-rendered assets and its typed copy; the agent rebuilds it on a canvas through
**tool calls**, **one page of HTML**, or **an editor driven by mouse and keyboard** (computer use). All three edit
the same document and are scored by the same renderer. On computer use the editor is the built-in one in one of six
layouts, or a real app (Inkscape, Penpot) that this server runs, locally or in Daytona
sandboxes. A real app's own document is read back on submit and scored the same way.

Reward (reference mode) `= 0.60·structure + 0.30·visual + 0.05·order + 0.05·background`, where *structure*
matches elements one-to-one (content, position, size, typography) and *visual* is multi-scale SSIM + colour
layout against `render(ground truth)`, normalised so an empty canvas scores 0. Description mode loosens geometry and adds
coverage of every asset and every line of copy.
"""

SCORING = """
**Structure (0.60).** Submitted and target elements are matched one-to-one with the Hungarian algorithm. A pair
scores `content × geometry` for images and `content × (0.62·geometry + 0.38·typography)` for text. Content is 1 for
the right asset (a look-alike asset earns partial credit by visual similarity) and 1 − normalised edit distance for
copy. Geometry averages a tolerant IoU, centre distance (σ = 2.5 % of the canvas diagonal) and log size ratio, on the
box that is actually drawn: for text, the extent of the glyphs, so an invisible box width is never scored.
Typography covers font, size, colour, alignment, weight, case, letter spacing and line height. The sum is divided by
`max(#target, #submitted)`, so extra elements cost as much as missing ones.

**Visual (0.30).** Both documents are rendered at 256 px by the same skia renderer and compared on an area-averaged
pyramid: SSIM at 128, 64 and 32 px plus colour-layout error at 32 px, each rescaled so a blank canvas is 0 and an exact
match is 1. Weighting the coarse scales keeps a few-pixel nudge from reading as a different design; precision is the
structure term's job. The target is `render(ground truth)`, never the source's own preview, so a perfect reconstruction
scores exactly 1.0.

**Order (0.05)** agreement of stacking order among overlapping matched pairs. **Background (0.05)** colour
distance of the page. Replaying the expert trajectory scores 1.000 on every task in the pack.
"""


DAYTONA_SVG = ('<svg class="dw-lg" viewBox="0 0 275 287" aria-hidden="true"><g fill="currentColor">'
               '<path d="M14.5584 193.736H114.275V227.925H14.5584V193.736Z"/><path d="M148.464 74.076H262.426V108.265H148.464V74.076Z"/><path d="M88.6338 84.6127L173.246 0L197.422 24.175L112.809 108.788L88.6338 84.6127Z"/><path d="M89.157 170.084L24.175 105.102L0 129.277L64.9819 194.259L89.157 170.084Z"/><path d="M174.629 217.911L106.133 286.407L81.9577 262.232L150.454 193.736L174.629 217.911Z"/><path d="M174.106 132.44L250.66 208.994L274.835 184.819L198.281 108.265L174.106 132.44Z"/><path d="M88.6338 48.434V131.057H54.4451L54.4451 48.434H88.6338Z"/><path d="M208.294 168.094V270.66H174.106V168.094H208.294Z"/></g></svg>')

# The page's look, in the Perpetual Research style of the DesignWorld report: paper, ink, one accent, a serif for
# headings. OpenEnv mounts this Blocks inside its own app and drops a nested Blocks' css=, so it travels as a
# <style> tag; Gradio's own theme variables are overridden for light and dark alike (the page is always paper).
STYLE = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=EB+Garamond:wght@400;500&family=Geist:wght@400;500;600&display=swap">
<style>
:root, body, body.dark, .dark, .gradio-container, body.dark .gradio-container, .dark .gradio-container {
  color-scheme: light;
  --checkbox-background-color: var(--dw-card); --checkbox-background-color-hover: var(--dw-card);
  --checkbox-background-color-focus: var(--dw-card); --checkbox-border-color: var(--dw-ink3);
  --checkbox-border-color-hover: var(--dw-ink); --checkbox-border-color-focus: var(--dw-ink); --checkbox-border-width: 1px;
  --checkbox-label-background-fill-hover: var(--dw-card); --checkbox-label-border-color-hover: var(--dw-ink);
  --checkbox-label-text-color: var(--dw-ink2); --checkbox-label-text-color-selected: var(--dw-ink);
  --input-background-fill-hover: var(--dw-card); --input-border-color-hover: var(--dw-ink); --input-placeholder-color: var(--dw-ink3);
  --block-label-border-color: transparent; --block-title-text-color: var(--dw-ink2); --accordion-text-color: var(--dw-ink);
  --button-secondary-text-color-hover: var(--dw-ink); --button-secondary-border-color-hover: var(--dw-ink);
  --button-primary-text-color-hover: #f6f1e8; --button-primary-border-color-hover: var(--dw-ink);
  --button-cancel-background-fill: transparent; --button-cancel-text-color: var(--dw-acc); --button-cancel-border-color: var(--dw-acc);
  --border-color-accent-subdued: var(--dw-hair); --panel-border-color: var(--dw-hair); --stat-background-fill: var(--dw-card);
  --table-text-color: var(--dw-ink); --table-row-focus: var(--dw-card); --link-text-color-active: var(--dw-acc);
  --error-background-fill: #fbeae4; --error-border-color: var(--dw-acc); --error-text-color: #8a2a12; --error-icon-color: var(--dw-acc);
  --color-accent-soft: rgba(212,80,47,.12); --shadow-spread: 0px;
  --dw-paper: #e9e3d8; --dw-card: #f6f2ea; --dw-ink: #16150f; --dw-ink2: #4a463d; --dw-ink3: #8a8476;
  --dw-hair: rgba(22,21,15,.16); --dw-acc: #d4502f;
  --body-background-fill: var(--dw-paper); --background-fill-primary: var(--dw-paper);
  --background-fill-secondary: var(--dw-card); --block-background-fill: transparent;
  --block-border-color: var(--dw-hair); --block-border-width: 0px; --block-radius: 0px; --block-shadow: none;
  --block-label-background-fill: transparent; --block-label-text-color: var(--dw-ink3); --block-label-border-width: 0px;
  --block-title-text-color: var(--dw-ink2); --block-info-text-color: var(--dw-ink3);
  --panel-background-fill: transparent; --panel-border-width: 0px;
  --body-text-color: var(--dw-ink); --body-text-color-subdued: var(--dw-ink3);
  --border-color-primary: var(--dw-hair); --border-color-accent: var(--dw-ink);
  --input-background-fill: var(--dw-card); --input-background-fill-focus: #fff; --input-border-color: var(--dw-hair);
  --input-border-color-focus: var(--dw-ink); --input-radius: 0px; --input-shadow: none; --input-shadow-focus: none;
  --button-large-radius: 0px; --button-small-radius: 0px; --radius-sm: 0px; --radius-md: 0px; --radius-lg: 0px;
  --button-primary-background-fill: var(--dw-ink); --button-primary-background-fill-hover: #2e2b24;
  --button-primary-text-color: #f6f1e8; --button-primary-border-color: var(--dw-ink);
  --button-secondary-background-fill: transparent; --button-secondary-background-fill-hover: rgba(22,21,15,.06);
  --button-secondary-text-color: var(--dw-ink); --button-secondary-border-color: var(--dw-ink);
  --button-border-width: 1px; --button-shadow: none; --button-shadow-hover: none; --button-shadow-active: none;
  --checkbox-background-color-selected: var(--dw-ink); --checkbox-border-color-selected: var(--dw-ink);
  --checkbox-label-background-fill: transparent; --checkbox-label-background-fill-selected: var(--dw-card);
  --checkbox-label-border-color: var(--dw-hair); --checkbox-label-border-color-selected: var(--dw-ink);
  --checkbox-label-border-width: 1px; --checkbox-label-shadow: none;
  --color-accent: var(--dw-acc); --color-accent-soft: rgba(212,80,47,.12); --link-text-color: var(--dw-ink);
  --link-text-color-hover: var(--dw-acc); --link-text-color-visited: var(--dw-ink);
  --code-background-fill: var(--dw-card); --table-border-color: var(--dw-hair); --table-even-background-fill: transparent;
  --table-odd-background-fill: transparent; --loader-color: var(--dw-acc);
  --font: "Geist", ui-sans-serif, system-ui, sans-serif; --font-mono: ui-monospace, SFMono-Regular, Menlo, monospace;
}
body, body.dark, gradio-app, .gradio-container, .main, .wrap { background: var(--dw-paper) !important; color: var(--dw-ink); }
label, label span, .wrap label, [data-testid="block-info"] { color: inherit; }
input[type=radio], input[type=checkbox] { accent-color: var(--dw-ink); }
.gradio-container { box-sizing: border-box !important; width: 100% !important; max-width: 1440px !important; margin: 0 auto !important; padding: 0 clamp(14px, 3vw, 40px) !important; overflow-x: clip; }
.gradio-container h1 { font-family: "EB Garamond", Georgia, serif !important; font-weight: 400 !important; letter-spacing: -.01em; }
/* OpenEnv's own title and tabs above ours */
.gradio-container > .main > .wrap > .contain > div > h1, .gradio-container .tab-wrapper button { font-family: var(--font); }
.tab-wrapper { border-bottom: 1px solid var(--dw-ink) !important; }
.tab-wrapper button, button[role="tab"] { font-family: var(--font) !important; font-size: 14px !important; color: var(--dw-ink3) !important; border-radius: 0 !important; }
button[role="tab"][aria-selected="true"], .tab-wrapper button.selected { color: var(--dw-ink) !important; border-color: var(--dw-ink) !important; }
.tab-container::after, .tab-wrapper .selected::after { background: var(--dw-ink) !important; }
button.lg, button.md, button.sm { font-family: var(--font) !important; font-weight: 500 !important; letter-spacing: -.005em; box-shadow: none !important; }
button.primary { border: 1px solid var(--dw-ink) !important; }
#dw-submit { background: var(--dw-acc) !important; border-color: var(--dw-acc) !important; color: #fff !important; }
#dw-submit:hover { filter: brightness(.94); }
.prose, .md { color: var(--dw-ink) !important; }
.prose code, .md code { background: var(--dw-card) !important; border: 1px solid var(--dw-hair); border-radius: 0 !important; }
.prose table, .md table { border-collapse: collapse; }
.prose th, .md th { color: var(--dw-ink3); font-weight: 500; border-bottom: 1px solid var(--dw-ink) !important; }
.prose td, .md td { border-bottom: 1px solid var(--dw-hair) !important; }
.label-accordion, .accordion, details { border: 0 !important; border-top: 1px solid var(--dw-hair) !important; border-radius: 0 !important; background: transparent !important; }
.image-container, .image-frame, .upload-container { background: var(--dw-card) !important; }
footer { opacity: .7; }
.form, .gr-form { background: transparent !important; border: 0 !important; box-shadow: none !important; gap: 12px !important; }
.form > div, .gr-form > div { background: transparent !important; }
fieldset, .block.padded { background: transparent !important; }

/* ── the header ── */
.dw-hero { padding: clamp(22px, 4vw, 44px) 0 8px; font-family: var(--font); color: var(--dw-ink); }
.dw-eyebrow { display: flex; flex-wrap: wrap; gap: 6px 14px; margin: 0 0 14px; font-size: 13px; color: var(--dw-ink2); }
.dw-eyebrow span + span::before { content: "·"; margin-right: 14px; color: var(--dw-ink3); }
.dw-title { margin: 0 !important; font: 400 clamp(46px, 3rem + 3vw, 96px)/.95 "EB Garamond", Georgia, serif !important; letter-spacing: -.025em; color: var(--dw-ink); }
.dw-lede { max-width: 760px; margin: 28px 0 0; font: 400 clamp(19px, 1rem + .6vw, 24px)/1.35 "EB Garamond", Georgia, serif; color: var(--dw-ink); }
.dw-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 14px 24px; margin-top: 22px; }
.dw-links { display: flex; flex-wrap: wrap; gap: 8px; }
.dw-links a { display: inline-flex; align-items: center; gap: 6px; padding: 7px 12px; border: 1px solid var(--dw-ink); color: var(--dw-ink) !important; text-decoration: none !important; font-size: 13.5px; font-weight: 500; }
.dw-links a:hover { background: var(--dw-ink); color: #f6f1e8 !important; }
.dw-links a.is-quiet { border-color: var(--dw-hair); color: var(--dw-ink2) !important; }
.dw-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0 clamp(12px, 2vw, 28px); margin-top: 28px; }
.dw-stats div { padding-top: 10px; border-top: 1px solid var(--dw-ink); }
.dw-stats b { display: block; font: 400 clamp(28px, 1.2rem + 1.6vw, 44px)/1 var(--font); letter-spacing: -.03em; }
.dw-stats span { display: block; margin-top: 6px; font-size: 12.5px; color: var(--dw-ink3); }
.dw-collab { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 14px; margin-top: 22px; padding: 14px 0; border-top: 1px solid var(--dw-hair); border-bottom: 1px solid var(--dw-hair); font-size: 13px; color: var(--dw-ink3); }
.dw-collab a { display: inline-flex; align-items: center; gap: 8px; color: var(--dw-ink) !important; text-decoration: none !important; font-size: 16px; font-weight: 600; letter-spacing: -.01em; }
.dw-collab a small { font-size: 13px; font-weight: 400; color: var(--dw-ink3); }
.dw-hero .dw-collab img.dw-lg, .dw-hero .dw-collab svg.dw-lg { height: 22px !important; width: auto !important; max-width: none !important; margin: 0 !important; display: block; }
.dw-hero .dw-collab img.dw-lg.is-pm { height: 15px !important; }
.dw-collab a, .dw-collab span { white-space: nowrap; }
.dw-hero .dw-collab > span, .dw-hero .dw-eyebrow, .dw-hero .dw-stats span { color: var(--dw-ink3) !important; }
.dw-hero .dw-lic { color: var(--dw-ink2) !important; }
.dw-lic { margin: 12px 0 0; font-size: 13px; color: var(--dw-ink2); }
.dw-lic a { color: var(--dw-ink) !important; }

/* ── the three steps ── */
.dw-step { display: flex; align-items: baseline; gap: 12px; margin: clamp(26px, 4vw, 44px) 0 6px; padding-top: 12px; border-top: 1px solid var(--dw-ink); font-family: var(--font); }
.dw-step b { font-size: 18px; font-weight: 600; letter-spacing: -.01em; color: var(--dw-ink); }
.dw-step .dw-n { display: inline-grid !important; place-items: center; flex: none; width: 26px !important; height: 26px !important; border-radius: 999px !important; background: var(--dw-ink) !important; color: #f6f1e8 !important; font: 500 12.5px/1 var(--font) !important; transform: translateY(-2px); }
.dw-step b { flex: none; }
.dw-step .dw-hint { font-size: 13.5px; color: var(--dw-ink3); }
#dw-task { padding: 12px 14px; background: var(--dw-card); border-left: 3px solid var(--dw-acc); }
#dw-task p { margin: 0; }
#dw-reward-card { padding: 12px 14px; background: var(--dw-card); }
.dw-formula { font-family: var(--font); font-size: 13px; color: var(--dw-ink2); }
.dw-formula { margin: 4px 0 0; line-height: 1.5; }

@media (max-width: 760px) {
  .dw-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); row-gap: 18px; }
  .dw-step .dw-hint { flex-basis: 100%; }
  .dw-step { flex-wrap: wrap; }
}
</style>
"""

HERO = f"""
<div class="dw-hero">
  <p class="dw-eyebrow"><span>OpenEnv environment</span><span>DesignWorld</span><span>1 December 2026</span></p>
  <h1 class="dw-title">DesignWorld Env</h1>
  <p class="dw-lede">Rebuild a real graphic design from its parts, in a browser replica of a design editor or a real
  app, through tool calls, one page of HTML, or mouse and keyboard. One renderer and one reward score every surface.</p>
  <div class="dw-row">
    <div class="dw-links">
      <a href="https://perpetualresearch.si/designworld/" target="_blank" rel="noopener">Read the blog ↗</a>
      <a href="https://huggingface.co/collections/FineEnvs/designworld-6b0d2eaea75522cac763304d" target="_blank" rel="noopener">Collection ↗</a>
      <a href="https://github.com/adithya-s-k/FineEnvs/tree/main/10-design-world" target="_blank" rel="noopener">Code ↗</a>
      <a class="is-quiet" href="/docs" target="_blank" rel="noopener">API docs ↗</a>
    </div>
  </div>
  <div class="dw-stats">
    <div><b>8</b><span>open editors: 6 replicas, Inkscape and Penpot</span></div>
    <div><b>3</b><span>surfaces: tools, HTML, computer use</span></div>
    <div><b>14</b><span>tools over MCP</span></div>
    <div><b>1.000</b><span>the expert replay's score on every task</span></div>
  </div>
  <div class="dw-collab">
    <span>Built by</span>
    <a href="https://huggingface.co/FineEnvs" target="_blank" rel="noopener"><img class="dw-lg" src="https://perpetualresearch.si/logos/huggingface.svg" alt="">Hugging Face <small>FineEnvs team</small></a>
    <span>in collaboration with</span>
    <a href="https://perpetualresearch.si" target="_blank" rel="noopener"><img class="dw-lg is-pm" src="https://perpetualresearch.si/logos/perpetual-mark-dark.png" alt="">Perpetual Research</a>
    <span>sandboxes by</span>
    <a href="https://www.daytona.io" target="_blank" rel="noopener">{DAYTONA_SVG}Daytona</a>
  </div>
  <p class="dw-lic">6 more real apps (LibreOffice Impress and Draw, Scribus, ONLYOFFICE, PhotoCraft, draw.io) and hosted
  evaluation are available to license: <a href="mailto:founders@vibemotion.ai?subject=DesignWorld%20environments">founders@vibemotion.ai</a>.</p>
</div>
"""


def _step(n: int, title: str, hint: str) -> str:
    return f'<div class="dw-step"><span class="dw-n">{n}</span><b>{title}</b><span class="dw-hint">{hint}</span></div>'


def _b64_image(data: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")


def _png(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


class Playground:
    def __init__(self, pack: TaskPack):
        self.pack = pack
        self.envs: OrderedDict[str, DesignCanvasEnvironment] = OrderedDict()
        self.lock = threading.Lock()

    # ------------------------------------------------------------ sessions

    def env(self, episode_id: str | None) -> DesignCanvasEnvironment | None:
        if not episode_id:
            return None
        with self.lock:
            env = self.envs.get(episode_id)
            if env is not None:
                self.envs.move_to_end(episode_id)
            return env

    def start(self, split, index, mode, surface, skin, previous=None):
        with self.lock:  # this tab's last episode is done with: free its app (a desktop, a browser page) first
            old = self.envs.pop(previous, None) if previous else None
        if old is not None:
            old.close()
        env = DesignCanvasEnvironment(self.pack)
        obs = env.reset(split=split, index=int(index), mode=mode, surface=surface, skin=skin)
        ep_id = obs.metadata["episode_id"]
        with self.lock:
            self.envs[ep_id] = env
            while len(self.envs) > 64:
                _, old = self.envs.popitem(last=False)
                old.close()
        return env, obs

    def call(self, episode_id, tool, args):
        env = self.env(episode_id)
        if env is None:
            raise gr.Error("Start a task first.")
        obs = env.step(CallToolAction(tool_name=tool, arguments=args))
        return obs

    def tools(self, episode_id):
        env = self.env(episode_id)
        if env is None:
            return []
        obs = env.step(ListToolsAction())
        return [t.name for t in obs.tools if t.name != "start_task"]


def build_ui(pack: TaskPack) -> gr.Blocks:
    pg = Playground(pack)
    splits = pack.splits()

    def index_range(s: str) -> str:
        return f"{s}: 0 – {pack.count(s) - 1:,}"
    default_split = "validation" if "validation" in splits else splits[0]

    def editor_frame(ep_id, skin):
        # Inline styles: OpenEnv mounts this Blocks inside its own app, which
        # drops a nested Blocks' css.
        if not ep_id:
            return ("<div style='height:220px;display:flex;align-items:center;justify-content:center;"
                    "opacity:.6;border:1px dashed rgba(22,21,15,.3);background:#f6f2ea;color:#4a463d'>Start a task to open the "
                    "editor.</div>")
        src = f"/editor/?episode={ep_id}&skin={skin}"
        # Sized by its width at the editor's own 1280x800 shape, never by 100vh: on a Space the page sits in an
        # iframe the Hub grows to fit its content, so vh there is that iframe's height and the editor ran away.
        return (f"<div style='width:100%'><iframe src='{src}' title='DesignGym editor' "
                f"style='display:block;width:100%;aspect-ratio:16/10;min-height:560px;max-height:880px;"
                f"border:1px solid #16150f;"
                f"background:#fff' allow='clipboard-write'></iframe>"
                f"<div style='text-align:right;margin-top:6px;font-size:12px'><a href='{src}' "
                f"target='_blank' rel='noopener'>Open the editor in a new tab ↗</a></div></div>")

    def task_info(task, obs_meta):
        app = obs_meta.get("app")
        where = f" · in {app['name']} (real app, {apps_status()['runs_on']})" if app else ""
        return (f"**{task['title']}** · {task['format']} · {task['canvas']['width']}×{task['canvas']['height']} px · "
                f"{task['stats']['n_elements']} layers ({task['stats']['n_text']} text) · {task['difficulty']} · "
                f"`{task['task_id']}` · episode `{obs_meta['episode_id']}`{where}")

    def screen_now(ep_id):
        ep = STORE.maybe(ep_id)
        if ep is None or ep.surface != "gui":
            return None
        obs = pg.call(ep_id, "screenshot", {})
        content = (obs.result.get("content") if isinstance(obs.result, dict)
                   else getattr(obs.result, "content", None)) or []
        for c in content:
            c = c if isinstance(c, dict) else c.model_dump()
            if c.get("type") == "image":
                return _b64_image(c["data"])
        return None

    def load(split, index, mode, surface, skin, previous=None, progress=gr.Progress()):
        count = pack.count(split)
        index = max(0, min(int(index or 0), count - 1))
        real = skin in REAL_SKINS
        if real and surface != "gui":
            raise gr.Error(f"{REAL_SKINS[skin][0]} is a real app: it runs on Computer use only.")
        if real and not apps_available()[0]:
            raise gr.Error(f"{REAL_SKINS[skin][0]} is not available on this server: {apps_available()[1]}")
        if real:
            progress(0, desc=f"Opening {REAL_SKINS[skin][0]} (a real app: the first one can take a minute)")
        env, obs = pg.start(split, index, mode, surface, skin, previous)
        meta = obs.metadata
        ep = STORE.get(meta["episode_id"])
        task = ep.task
        gallery = [(str(p), aid) for aid, p in ep.assets.items()]
        target = _png(pack.target_png(task, 768)) if mode == "reference" else None
        brief = task["description"] if mode == "description" else ""
        tools = pg.tools(meta["episode_id"])
        return (
            meta["episode_id"], index,
            task_info(task, meta),
            gr.update(value=target, visible=mode == "reference"),
            gr.update(value=brief, visible=mode == "description"),
            gallery,
            gr.update(value=editor_frame(meta["episode_id"], skin), visible=not real),
            _png(ep.render_png(768)),
            meta["instructions"],
            gr.update(choices=tools, value=tools[0] if tools else None),
            "", None, "", "*Not submitted yet.*", {},
            gr.update(visible=surface == "html"),
            gr.update(visible=real),
            screen_now(meta["episode_id"]) if real else None,
            gr.update(visible=real),
        )

    def act_on_screen(ep_id, tool, args):
        if not ep_id or STORE.maybe(ep_id) is None:
            raise gr.Error("Start a task first.")
        text, _, _ = call_tool(ep_id, tool, json.dumps(args))
        return screen_now(ep_id), text

    def click_screen(ep_id, kind, evt: gr.SelectData):
        x, y = (int(v) for v in evt.index)
        return act_on_screen(ep_id, kind, {"coordinate": [x, y]})

    def read_from_app(ep_id):
        ep = STORE.maybe(ep_id)
        if ep is None:
            raise gr.Error("Start a task first.")
        if not ep.read_app():
            raise gr.Error("Only a running real-app episode has a document to read.")
        return _png(ep.render_png(768))

    def apps_table(check):
        st = apps_status(check=check)
        rows = ["| App | Skin |", "|---|---|"] + [f"| {a['name']} | `{a['skin']}` |" for a in st["apps"]]
        md = [f"Real apps run **{st['runs_on']}**" + (f" (up to {st['desktops']} desktop episodes at once)"
                                                       if st["runs_on"] == "daytona" else "") + ".", "", *rows]
        if "sandboxes" in st:
            md += ["", "| Sandbox | Role | State | CPU | Memory | Episodes now |", "|---|---|---|---:|---:|---:|"]
            md += [f"| `{b['id']}` | {b['role']} | {b['state']} | {b['cpu']} | {b['memory_gb']} GB | {b['episodes']} |"
                   for b in st["sandboxes"]] or ["| none yet | | | | | |"]
        if "endpoints" in st:
            md += ["", "| Endpoint | Role | Up |", "|---|---|---|"]
            md += [f"| `{e['url']}` | {e['role']} | {('yes' if e['up'] else 'no') if 'up' in e else 'not checked'} |"
                   for e in st["endpoints"]]
        return "\n".join(md)

    def shuffle(split, mode, surface, skin, previous=None):
        return load(split, random.randrange(pack.count(split)), mode, surface, skin, previous)

    def step_index(split, index, delta, mode, surface, skin, previous=None):
        return load(split, (int(index or 0) + delta) % pack.count(split), mode, surface, skin, previous)

    def render_now(ep_id):
        ep = STORE.maybe(ep_id)
        return _png(ep.render_png(768)) if ep else None

    def call_tool(ep_id, tool, args_text):
        if not tool:
            raise gr.Error("Pick a tool.")
        try:
            args = json.loads(args_text) if args_text and args_text.strip() else {}
        except json.JSONDecodeError as exc:
            raise gr.Error(f"Arguments are not JSON: {exc}") from None
        obs = pg.call(ep_id, tool, args)
        text, image = "", None
        if obs.error is not None:
            text = f"❌ {obs.error.message}"
        else:
            res = obs.result
            content = (res.get("content") if isinstance(res, dict) else getattr(res, "content", None)) or []
            for c in content:
                c = c if isinstance(c, dict) else c.model_dump()
                if c.get("type") == "image":
                    image = _b64_image(c["data"])
                elif c.get("type") == "text":
                    text += c["text"]
            if isinstance(res, dict) and res.get("is_error"):
                text = "❌ " + text
        if obs.done:
            text += f"\n\n**Episode done · reward {obs.reward:.3f}**"
        return text, image, render_now(ep_id)

    def tool_template(tool):
        examples = {
            "add_image": {"asset_id": "a1", "x": 0, "y": 0, "width": 400},
            "add_text": {"text": "Summer\nSale", "x": 80, "y": 120, "font_family": "Montserrat",
                         "font_size": 96, "color": "#1d1d1f", "align": "left"},
            "add_shape": {"shape": "rect", "x": 100, "y": 100, "width": 300, "height": 120,
                          "fill": "#e63946", "radius": 24},
            "update_element": {"element_id": "e1", "properties": {"x": 40, "y": 40}},
            "delete_element": {"element_id": "e1"},
            "duplicate_element": {"element_id": "e1", "dx": 20, "dy": 20},
            "reorder_element": {"element_id": "e1", "to": "front"},
            "align_elements": {"element_ids": ["e1"], "alignment": "center"},
            "set_background": {"color": "#f4efe6"},
            "list_fonts": {"query": "sans"},
            "write_html": {"html": "<div id=\"canvas\">…</div>"},
        }
        return json.dumps(examples.get(tool, {}), indent=2)

    def read_html(ep_id):
        ep = STORE.maybe(ep_id)
        if ep is None:
            raise gr.Error("Start a task first.")
        return ep.html()

    def write_html(ep_id, html):
        text, _, img = call_tool(ep_id, "write_html", json.dumps({"html": html}))
        return text, img

    def replay_expert(ep_id, progress=gr.Progress()):
        ep = STORE.maybe(ep_id)
        if ep is None:
            raise gr.Error("Start a task first.")
        if ep.done:
            raise gr.Error("This episode is finished; load the task again.")
        gt = pack.gt_doc(ep.task)
        lines = []
        if ep.realapp is not None:  # a real app: the ground truth is written into the app's own document
            backend, session = ep.realapp
            backend.write_doc(session, gt)
            lines.append(f"Wrote the {len(gt.elements)} target elements into {REAL_SKINS[ep.skin][0]}. "
                         "Submit to read the app's document back and score it.")
            return "\n".join(lines), render_now(ep_id)
        if ep.surface == "gui":  # the built-in editor on computer use: the editor shows the document as it changes
            ep.apply("replace_document", {"document": gt.model_dump(mode="json")}, "expert")
            return f"Set the editor's document to the {len(gt.elements)} target elements.", render_now(ep_id)
        if ep.surface == "html":
            text, _, _ = call_tool(ep_id, "write_html", json.dumps({"html": expert.html_page(gt)}))
            lines.append(f"write_html → {text[:120]}")
        else:
            calls = [c for c in expert.tool_calls(gt) if c["name"] != "submit"]
            for c in progress.tqdm(calls, desc="Replaying"):
                text, _, _ = call_tool(ep_id, c["name"], json.dumps(c["arguments"]))
                lines.append(f"{c['name']}({json.dumps(c['arguments'], ensure_ascii=False)[:90]}) → {text[:60]}")
        return "\n".join(lines), render_now(ep_id)

    def submit(ep_id):
        ep = STORE.maybe(ep_id)
        if ep is None:
            raise gr.Error("Start a task first.")
        pg.call(ep_id, "submit", {})
        g = ep.result
        rows = [("Structure", g.structure, CONFIGS[g.mode].w_structure),
                ("Visual", g.visual, CONFIGS[g.mode].w_visual)]
        if g.mode == "description":
            rows.append(("Coverage", g.coverage, CONFIGS[g.mode].w_coverage))
        rows += [("Order", g.order, CONFIGS[g.mode].w_order),
                 ("Background", g.background, CONFIGS[g.mode].w_background)]
        table = "\n".join(f"| {n} | {v:.3f} | × {w:.2f} |" for n, v, w in rows)
        md = (f"### Reward {g.total:.3f}\n\nMatched **{g.n_matched}/{g.n_gt}** target elements, "
              f"{g.n_submitted} submitted.\n\n| Term | Score | Weight |\n|---|---|---|\n{table}")
        return md, g.as_dict(), render_now(ep_id)

    def trajectory(ep_id):
        ep = STORE.maybe(ep_id)
        return {"episode_id": ep_id, "steps": len(ep.log), "log": ep.log} if ep else {}

    with gr.Blocks() as demo:
        # OpenEnv wraps this Blocks in its own app, which drops a nested css=;
        # a style tag still applies. It lets the playground (and the editor in
        # it) use the full window width instead of Gradio's centred column.
        gr.HTML(STYLE + HERO, padding=False)
        episode = gr.State(None)
        gr.HTML(_step(1, "Choose a task", "a design from the task pack, how to build it, and in which editor"),
                padding=False)
        with gr.Row(equal_height=False):
            split = gr.Dropdown(splits, value=default_split, label="Split", scale=1, min_width=120)
            index = gr.Number(value=0, precision=0, label="Task index", minimum=0, scale=1, min_width=120,
                              maximum=pack.count(default_split) - 1, info=index_range(default_split))
            mode = gr.Radio(MODE_CHOICES, value="reference", label="Mode", scale=2, min_width=260)
            surface = gr.Radio(SURFACE_CHOICES, value="tools", label="Surface", scale=2, min_width=260)
            skin = gr.Dropdown(skin_choices("tools"), value="figma", label="Editor", scale=2, min_width=220,
                               info="Real apps (Inkscape, Penpot) are listed under Computer use"
                               if apps_available()[0] else "Real apps are not set up on this server")
        with gr.Row(equal_height=True):
            shuffle_btn = gr.Button("Shuffle a task", variant="primary", min_width=160)
            prev_btn = gr.Button("← Previous", min_width=120)
            load_btn = gr.Button("Load this index", min_width=140)
            next_btn = gr.Button("Next →", min_width=120)
        info = gr.Markdown("*No task yet: click “Shuffle a task”.*", elem_id="dw-task")
        gr.HTML(_step(2, "Work on it", "in the live editor, by tool calls, as one HTML page, or replay the expert"),
                padding=False)

        # The editor gets the whole width; everything else sits around it.
        with gr.Tabs():
            with gr.Tab("Editor"):
                editor = gr.HTML(editor_frame(None, "figma"))
                # a real app runs behind the server: its screen, driven through the same GUI tools the agent has
                with gr.Column(visible=False) as app_box:
                    screen = gr.Image(label="App screen (what the agent sees; click it to act there)", type="pil",
                                      interactive=False, buttons=[])
                    with gr.Row(equal_height=False):
                        click_kind = gr.Radio(CLICK_CHOICES, value="left_click", label="Clicking the screen does",
                                              scale=2)
                        type_box = gr.Textbox(label="Text", placeholder="typed at the keyboard focus", scale=3)
                        type_btn = gr.Button("Type", scale=1, size="md")
                        key_box = gr.Textbox(label="Key", placeholder="enter, escape, ctrl+z, shift+up", scale=2)
                        key_btn = gr.Button("Press", scale=1, size="md")
                        screen_btn = gr.Button("Refresh screen", scale=1, size="md")
                    screen_out = gr.Markdown()
            with gr.Tab("Tool call"):
                with gr.Row():
                    tool = gr.Dropdown([], label="Tool", scale=3)
                    run_btn = gr.Button("Call tool", variant="primary", scale=1)
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        args = gr.Code(label="Arguments (JSON)", language="json", value="{}",
                                       lines=10)
                        tool_out = gr.Markdown()
                    tool_img = gr.Image(label="Tool image output", type="pil", height=420,
                                        interactive=False, scale=1)
            with gr.Tab("HTML"):
                html_hint = gr.Markdown("Load a task with **Surface = HTML** to use `write_html`.",
                                        visible=True)
                html_code = gr.Code(label="Page", language="html", lines=22)
                with gr.Row():
                    read_btn = gr.Button("Read current page")
                    write_btn = gr.Button("write_html", variant="primary")
                html_out = gr.Markdown()
            with gr.Tab("Expert"):
                gr.Markdown("Replays the ground truth as the tool calls (or the one HTML page) that build it: the SFT "
                            "trajectory, which scores 1.000. On computer use it sets the editor's document; in a real "
                            "app it writes the design into the app's own document, which Submit then reads back.")
                expert_btn = gr.Button("Replay expert trajectory", variant="primary")
                expert_out = gr.Textbox(label="Calls", lines=16)
            with gr.Tab("Trajectory"):
                traj_btn = gr.Button("Refresh")
                traj = gr.JSON()

        gr.HTML(_step(3, "Score it", "the target, the canvas as the grader sees it, and the reward"), padding=False)
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=280):
                target = gr.Image(label="Target (render of the ground truth)", type="pil",
                                  height=360, interactive=False)
                brief = gr.Textbox(label="Design brief", lines=16, visible=False,
                                   interactive=False)
            with gr.Column(scale=1, min_width=280):
                canvas = gr.Image(label="Current canvas (as scored)", type="pil", height=360,
                                  interactive=False)
            with gr.Column(scale=1, min_width=280):
                submit_btn = gr.Button("Submit and score", variant="primary", elem_id="dw-submit")
                refresh_btn = gr.Button("Re-render the canvas")
                read_app_btn = gr.Button("Read the document from the app", visible=False)
                result = gr.Markdown("*Not submitted yet.*", elem_id="dw-reward-card")
                gr.HTML('<p class="dw-formula">Reward = 0.60 · structure + 0.30 · visual + 0.05 · order + '
                        '0.05 · background. An empty canvas scores 0; the expert’s replay scores 1.000.</p>',
                        padding=False)
                with gr.Accordion("Score breakdown (per element)", open=False):
                    details = gr.JSON()
        gr.HTML(_step(4, "Under the hood", "assets, the real apps, the agent's instructions and the reward"),
                padding=False)
        with gr.Accordion("Assets", open=False):
            assets = gr.Gallery(label="Assets (id under each)", columns=8, height=240,
                                object_fit="contain", allow_preview=True)
        with gr.Accordion("Real apps on this server", open=False):
            apps_md = gr.Markdown(apps_table(False))
            apps_btn = gr.Button("Check what is up")
        with gr.Accordion("Instructions the agent receives", open=False):
            instructions = gr.Markdown()
        with gr.Accordion("How the reward is computed", open=False):
            gr.Markdown(INTRO)
            gr.Markdown(SCORING)

        outputs = [episode, index, info, target, brief, assets, editor, canvas, instructions, tool,
                   tool_out, tool_img, html_out, result, details, html_hint, app_box, screen, read_app_btn]
        load_btn.click(load, [split, index, mode, surface, skin, episode], outputs)
        shuffle_btn.click(shuffle, [split, mode, surface, skin, episode], outputs)
        prev_btn.click(lambda s, i, m, su, sk, e: step_index(s, i, -1, m, su, sk, e),
                       [split, index, mode, surface, skin, episode], outputs)
        next_btn.click(lambda s, i, m, su, sk, e: step_index(s, i, 1, m, su, sk, e),
                       [split, index, mode, surface, skin, episode], outputs)
        split.change(lambda s: gr.update(maximum=pack.count(s) - 1, info=index_range(s)), [split], [index])
        tool.change(tool_template, [tool], [args])
        run_btn.click(call_tool, [episode, tool, args], [tool_out, tool_img, canvas]).then(
            screen_now, [episode], [screen])
        read_btn.click(read_html, [episode], [html_code])
        write_btn.click(write_html, [episode, html_code], [html_out, canvas])
        expert_btn.click(replay_expert, [episode], [expert_out, canvas])
        traj_btn.click(trajectory, [episode], [traj])
        refresh_btn.click(render_now, [episode], [canvas])
        submit_btn.click(submit, [episode], [result, details, canvas])
        def pick_skin(ep_id, sk):
            # the built-in editor's layout can change on a live episode; a real app needs a new one (Load)
            ep = STORE.maybe(ep_id)
            live = ep is not None and ep.skin not in REAL_SKINS and sk not in REAL_SKINS
            return editor_frame(ep_id, sk) if live else editor_frame(None, sk)

        def pick_surface(su, sk):
            # only offer the editors this surface can use; a real app falls back to the default layout
            return gr.update(choices=skin_choices(su), value=sk if su == "gui" or sk not in REAL_SKINS else "figma")

        skin.change(pick_skin, [episode, skin], [editor])
        surface.change(pick_surface, [surface, skin], [skin])
        screen.select(click_screen, [episode, click_kind], [screen, screen_out])
        type_btn.click(lambda e, t: act_on_screen(e, "type", {"text": t}), [episode, type_box], [screen, screen_out])
        key_btn.click(lambda e, k: act_on_screen(e, "key", {"keys": k}), [episode, key_box], [screen, screen_out])
        screen_btn.click(lambda e: (screen_now(e), ""), [episode], [screen, screen_out])
        read_app_btn.click(read_from_app, [episode], [canvas])
        apps_btn.click(lambda: apps_table(True), [], [apps_md])
    return demo
