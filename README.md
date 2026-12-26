# AI-Builder-Minecraft

**A free, open-source AI builder for Minecraft.** Type what you want in chat, or paste
a picture, and AI (Claude or Gemini) designs it and builds it in your world: houses,
castles, ships, statues from a photo, and pixel art. No mods or plugins needed.

An in-game AI builder for a Minecraft Java server. An op types `!design <description>`
in chat (optionally with an image link as a reference), an AI designs the build as
OpenSCAD code, the code is rendered to meshes, the meshes are turned into blocks, and
the blocks are placed in front of the player over RCON.

It runs as a separate Python program next to the server. No mods or plugins are
needed, so it works on vanilla, Fabric and modded servers alike, and removing it leaves
the server exactly as before.

See [overview.md](overview.md) for how it works in detail.

## Demos

**`!design a pirate ship`**: one sentence, previewed, then placed in seconds.

https://github.com/user-attachments/assets/034682f0-e204-45f1-8169-7d78290a1be5

**`!design me a statue of a king`**, then `!designfix make it out of diamonds instead of gold`.

https://github.com/user-attachments/assets/1d69f677-5388-4626-8e38-76ea43da73e3

**`!statue <picture>`**: a 3D statue of 1.4 million blocks from a single picture.

https://github.com/user-attachments/assets/0031922c-8108-4da6-8972-4481493f88bd

## How it works

```
chat line in logs/latest.log  (ops only)
  -> player position and facing, over RCON
  -> Claude or Gemini writes OpenSCAD code, one part per block type
  -> OpenSCAD renders a mesh per part
  -> the meshes are voxelized into a block grid
  -> a hologram preview is shown in game
  -> !place builds it with /fill commands over RCON
```

## Commands (ops only)

| Command | What it does |
|---|---|
| `!design <description>` | The AI designs it and shows a preview to place |
| `!design <image link> <description>` | The same, using the picture as a reference |
| `!designfix <changes>` | The AI changes your last design, e.g. `!designfix make the roof taller` |
| `!interior [what you want]` | The AI furnishes the inside of your last design, e.g. `!interior a cozy two-room cottage` |
| `!pos1`, `!pos2` | Mark the two corners of a box around any build, at the block you stand in |
| `!edit <changes>` | The AI changes the build in that box and shows the changes as a preview (red glass = removed), e.g. `!edit add a chimney`; `!place` applies them |
| `!editundo` | Takes back your last placed `!edit` |
| `!move` | Moves the preview to where you stand, facing where you look |
| `!place` | Builds the preview where it is (or your last design where you stand) |
| `!save <name>` | Saves your last design for later (kept across restarts) |
| `!load <name>` | Loads a saved design and shows its preview |
| `!saves` | Lists your saved designs |
| `!export` | Saves your last design as a schematic file (`.schem`) in `work/schematics/` |
| `!pixelart <image link> [width]` | Builds the picture as a flat wall (no AI) |
| `!statue <image or .glb link> [model] [height]` | Builds a 3D statue from a picture (image-to-3D model) or a mesh; height 40-256 blocks, default 180 |
| `!statue <mesh link or name> <image link> [height]` | Builds a mesh and checks it against its picture (with `!statuecheck on`) |
| `!statue list` | Lists the 3D models and saved meshes |
| `!statuecheck [on\|off]` | Shows or switches the AI's colour and shape check of a statue |
| `!designstop` | Stops the running build, or removes your preview |
| `!designai [claude\|gemini]` | Shows or switches the AI |
| `!designanim [on\|off]` | Shows or switches the builder crew animation |
| `!designreview [on\|off]` | Shows or switches the AI's check of its own build |
| `!designbest [on\|off]` | Makes two designs and keeps the better one (about twice the AI usage) |
| `!designhelp` | Lists the commands |

Only players in the server's `ops.json` can trigger builds, since every build uses
your AI subscription. Image links must be short direct links (chat is capped at 256
characters).

## Quick setup with an AI agent

On the machine that runs your Minecraft server, open an AI coding agent such as
[Claude Code](https://www.anthropic.com/claude-code) and tell it:

```
Set up this Minecraft builder for me by following
https://github.com/AugustZhang1/AI-Builder-Minecraft/blob/main/AI_SETUP.md
```

It installs everything, asks before changing your server, and tells you when to log in
to your AI account. To do it by hand instead, follow the steps below.

## Requirements

- A Minecraft Java 1.21.x server, on the same machine (the builder reads the server's
  `logs/latest.log`, `ops.json` and `server.properties`).
- Python 3.12 or newer.
- OpenSCAD with the Manifold backend: either Docker (easiest), or a native
  [development snapshot](https://openscad.org/downloads.html#snapshots). The old
  2021.01 release found in most package managers is too slow.
- An AI command-line tool, logged in:
  - [Claude Code](https://www.anthropic.com/claude-code) (`claude`), which runs on your
    Claude subscription (the default), and/or
  - [Google Antigravity](https://antigravity.google) (`agy`), for Gemini.

The steps below are for Linux. Windows works too for running it by hand (use
`venv\Scripts\python` and Docker Desktop).

## Install

1. **Enable RCON** in the server's `server.properties`, then restart the server:

   ```properties
   enable-rcon=true
   rcon.port=25575
   rcon.password=<a long random password>
   ```

   Keep the RCON port closed to the internet; the builder connects on `127.0.0.1` and
   reads the password from this file.

2. **Get the code and its Python libraries:**

   ```bash
   git clone https://github.com/AugustZhang1/AI-Builder-Minecraft.git ~/mcmcp
   cd ~/mcmcp
   python3 -m venv venv
   venv/bin/pip install -r requirements.txt
   ```

3. **Set up OpenSCAD**, one of:
   - **Docker:** install Docker, let your user run it
     (`sudo usermod -aG docker $USER`, then log in again) and run
     `docker pull openscad/openscad:dev`. Nothing else to configure.
   - **Native:** install a development snapshot and set `MCMCP_OPENSCAD` (see step 5) to
     the full path of its `openscad` program.

4. **Install and log in to the AI CLI** as the user that will run the builder:

   ```bash
   curl -fsSL https://claude.ai/install.sh | bash
   claude        # then type /login and follow the link
   ```

   For Gemini, also install Google Antigravity and sign in with Google, then switch in
   game with `!designai gemini`:

   ```bash
   curl -fsSL https://antigravity.google/cli/install.sh | bash
   agy           # then sign in with Google
   ```

5. **Tell it where your server is:**

   ```bash
   export MCMCP_SERVER_DIR=/path/to/your/minecraft/server
   ```

   | Variable | Meaning | Default |
   |---|---|---|
   | `MCMCP_SERVER_DIR` | The Minecraft server folder | `./server` |
   | `MCMCP_WORK_DIR` | Where build files and settings are saved | `./work` |
   | `MCMCP_OPENSCAD` | Path to a native OpenSCAD binary | unset: use Docker |
   | `MCMCP_OPENSCAD_JOBS` | Parts rendered at the same time | 4 |
   | `HF_TOKEN` | Hugging Face token, needed for `!statue` from a picture | unset |
   | `MCMCP_STATUE_DIR` | Where statue meshes are saved | `./statues` |
   | `MCMCP_MODEL_DIR` | Where the face/eye detector models are downloaded | `./models` |

   These can also go in a `.env` file in the project folder (see `.env.example`).

6. **Try it offline** (no server needed). This designs, renders and voxelizes, and
   saves `design.scad`, `blocks.json` and `preview.png` in a folder under `work/`:

   ```bash
   venv/bin/python -m mcmcp.main --once "a small stone watchtower" --ai claude
   ```

7. **Run it:**

   ```bash
   venv/bin/python -m mcmcp.main
   ```

   Then type `!designhelp` in game.

### Run it as a service (systemd)

To keep it running in the background and start it at boot, fill in the template
`deploy/mcmcp.service` and install it. Run this from `~/mcmcp`, as the same user and in
the same shell where `claude` works, with your server folder filled in:

```bash
SERVER=/path/to/your/minecraft/server
sed -e "s|__USER__|$USER|g" \
    -e "s|__MCMCP_DIR__|$PWD|g" \
    -e "s|__SERVER_DIR__|$SERVER|g" \
    -e "s|__OPENSCAD__|$(command -v openscad)|g" \
    -e "s|__PATH__|$PATH|g" \
    deploy/mcmcp.service | sudo tee /etc/systemd/system/mcmcp.service
sudo systemctl daemon-reload
sudo systemctl enable --now mcmcp
journalctl -u mcmcp -f
```

If `openscad` isn't installed, `MCMCP_OPENSCAD` is left empty and Docker is used. The
service runs at low priority with CPU and memory caps, so rendering can't starve the
game. If your server itself runs as a systemd service (say `minecraft.service`), you can
add `BindsTo=minecraft.service` and `After=minecraft.service` under `[Unit]`, and set
`WantedBy=minecraft.service`, so the builder starts and stops with it.

**Uninstall:** `sudo systemctl disable --now mcmcp`, then delete
`/etc/systemd/system/mcmcp.service` and the `~/mcmcp` folder. RCON can be switched off
again in `server.properties`.

## MCP mode

The builder can also run as an [MCP](https://modelcontextprotocol.io) server, so an MCP
client (Claude Code, Claude Desktop, ...) can build in your world. It has the tools
`design`, `fix`, `move`, `place`, `pixelart` and `stop`; each takes the name of an
online player, builds in front of them, and returns the chat lines they saw.

Do the install steps above first (RCON, the code, OpenSCAD and the AI CLI); the MCP
client must run on the same machine as the Minecraft server. Then add it to your client,
for Claude Code:

```
claude mcp add mcmcp -e PYTHONPATH=/path/to/mcmcp -e MCMCP_SERVER_DIR=/path/to/your/minecraft/server -- /path/to/mcmcp/venv/bin/python -m mcmcp.main --mcp
```

For other clients, use the same command, arguments and environment in their MCP
settings. On Windows the Python path is `venv\Scripts\python.exe`. The client starts
the server itself (over stdio), so there is nothing to keep running. The variables can
also go in the `.env` file in the project folder instead of `-e`.

Then ask the client, for example: "design a small stone watchtower for player Steve",
and "place it" once you like the preview.

- The tools do the same as the chat commands `!design`, `!designfix`, `!move`, `!place`,
  `!pixelart` and `!designstop`. The other commands are chat only.
- There is no ops check in MCP mode: whoever can use the MCP client can build.
- It is a separate process from the chat service, with its own build lock and last
  designs, so don't run builds from chat and from MCP at the same time.
- The AI is the one chosen with `!designai`.

## Settings

Everything else is in `mcmcp/config.py`: the AI models, build size limits, placement
speed, banned blocks (fluids, TNT, falling blocks, portals, spawners...), and the
defaults for the animation, review, best-of-two and statue options.

## Tests

```bash
venv/bin/pip install pytest
venv/bin/python -m pytest tests
```

They need no server, AI or Docker. One test renders with a real OpenSCAD and is skipped if
none is installed.

## License

MIT, see [LICENSE](LICENSE).
