"""Settings. Override any path with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env(path: Path) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ if not already set."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and (
            (val.startswith('"') and val.endswith('"'))
            or (val.startswith("'") and val.endswith("'"))
        ):
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)


load_env(ROOT / ".env")

# Minecraft server folder (logs/latest.log, ops.json, server.properties).
SERVER_DIR = Path(os.environ.get("MCMCP_SERVER_DIR", ROOT / "server"))
LOG_FILE = SERVER_DIR / "logs" / "latest.log"
OPS_FILE = SERVER_DIR / "ops.json"

# Per-build artifacts (.scad, parts.json, STLs, log).
WORK_DIR = Path(os.environ.get("MCMCP_WORK_DIR", ROOT / "work"))

# OpenSCAD command prefix. "{cwd}" is replaced with the build folder, and OpenSCAD is run
# inside that folder with relative file names. By default it runs in Docker; set
# MCMCP_OPENSCAD to a native OpenSCAD binary to use that instead.
_openscad = os.environ.get("MCMCP_OPENSCAD")
OPENSCAD_CMD = [_openscad] if _openscad else [
    "docker", "run", "--rm", "-v", "{cwd}:/w", "-w", "/w", "openscad/openscad:dev", "openscad",
]
OPENSCAD_TIMEOUT = 180  # seconds per part
OPENSCAD_JOBS = int(os.environ.get("MCMCP_OPENSCAD_JOBS") or 4)  # parts rendered at the same time

# Claude CLI (subscription).
CLAUDE_MODEL = "claude-opus-5-6"
CLAUDE_EFFORT = "medium"
CLAUDE_TIMEOUT = 900  # seconds for the whole call

# Gemini through the agy CLI (Google Antigravity).
GEMINI_MODEL = "gemini-3.8-flash-high"
PROVIDERS = ("claude", "gemini")
SETTINGS_FILE = WORK_DIR / "settings.json"  # {"provider": "claude" | "gemini"}, set with !designai
HEARTBEAT_SECONDS = 30

# Build limits.
START_ROOM = 16                    # the quick free-space check before designing
GAP = 3                            # blocks between the player and the build's front
MAX_SIDE = 256                     # widest/deepest build; its chunks are force-loaded while placing
FALLBACK_BLOCK = "minecraft:stone"  # for blocks without a better stand-in (blocks.stand_in)
ANIMATE = True                     # !design: builders, corner markers and scaffolding (animate.py)
REVIEW = True                      # !design: the AI checks a preview of its build once and may fix it
BEST = False                       # !design: two designs at once, the AI keeps the better one (twice the AI usage)
SMOOTH = True                      # stairs and slabs on sloped surfaces (build.smooth)
CREW_SIZE = 3                      # armor-stand builders
GHOST_MAX_ENTITIES = 2000          # !design preview: most block display entities in the hologram
GHOST_CLEAR_SECONDS = 10           # !design preview: how long removing one may wait for its chunks to load
# Never placed; swapped for a look-alike (blocks.stand_in). Fluids and fire, TNT, falling blocks (plus every
# *_concrete_powder), portals, blocks survival players can't break, and spawners.
BANNED_BLOCKS = frozenset("minecraft:" + b for b in (
    "water", "lava", "fire", "soul_fire", "bubble_column", "tnt",
    "sand", "red_sand", "gravel", "suspicious_sand", "suspicious_gravel", "dragon_egg",
    "anvil", "chipped_anvil", "damaged_anvil", "pointed_dripstone", "scaffolding", "powder_snow",
    "nether_portal", "end_portal", "end_gateway", "end_portal_frame",
    "bedrock", "barrier", "light", "structure_void", "structure_block", "jigsaw",
    "command_block", "chain_command_block", "repeating_command_block", "reinforced_deepslate",
    "moving_piston", "piston_head", "spawner", "trial_spawner", "vault",
))

# Placement rate limit.
FILL_MAX_VOLUME = 4096             # blocks per /fill command (hard game limit is 32,768)
BLOCKS_PER_SECOND = 40000
MIN_COMMAND_DELAY = 0.001          # seconds between placement commands
SLOW_REPLY = 0.01                  # seconds; placing pauses after a command that took longer (a busy server)

# !interior (the AI redoes the inside of a design).
INTERIOR_SKIN = 1                  # blocks of the outer shell that stay as they are
INTERIOR_MAX_CELLS = 100_000       # largest map crop (cells) sent to the AI
EDIT_MAX_CELLS = 100_000           # !edit: largest selection (cells), e.g. 50x50x40

# !pixelart (no AI). Sizes come from the image and the free space; these are sanity caps.
PIXELART_MAX_SIDE = 512            # px, longest side after sprite detection
PIXELART_MIN_WIDTH = 8
PALETTE_FILE = Path(__file__).resolve().parent / "palette.json"
BLOCK_COLORS_FILE = Path(__file__).resolve().parent / "block_colors.json"  # build previews

IMAGE_MAX_BYTES = 8_000_000
IMAGE_MAX_SIDE = 1568              # px, longest side sent to Claude

# !statue (image-to-3D models and saved meshes).
STATUE_DIR = Path(os.environ.get("MCMCP_STATUE_DIR", ROOT / "statues"))  # saved and pre-loaded .glb meshes
STATUE_MODEL = "hunyuan"           # default model (tencent/Hunyuan3D-2.1)
STATUE_HEIGHT = 180                # blocks tall by default (capped by the world limits); more height, more detail
STATUE_TIMEOUT = 600               # seconds to wait for model generation
MESH_MAX_BYTES = 50_000_000        # max download size for .glb meshes (50 MB)
STATUE_CHECK = False               # AI check of a statue against its picture (colours + shape report); !statuecheck on|off
STATUE_EYES = True                 # find the eyes on the mesh's front and paint them onto the blocks
MODEL_DIR = Path(os.environ.get("MCMCP_MODEL_DIR", ROOT / "models"))  # face/eye detector .onnx files (downloaded once)


def server_properties() -> dict[str, str]:
    """server.properties as a dict; empty if the file is missing."""
    props = {}
    path = SERVER_DIR / "server.properties"
    if not path.exists():
        return props
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            props[k.strip()] = v.strip()
    return props


def world_dir() -> Path:
    """The world folder (level-name in server.properties), whose region files !edit reads."""
    return SERVER_DIR / server_properties().get("level-name", "world")


def rcon_settings() -> tuple[str, int, str]:
    """(host, port, password) read from server.properties."""
    props = server_properties()
    return "127.0.0.1", int(props.get("rcon.port", 25575)), props["rcon.password"]

