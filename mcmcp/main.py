"""AI-Builder-Minecraft: the chat service and its command line."""
from __future__ import annotations

import argparse
import logging
import threading

from . import animate, config, ghost, offline
from .chat import parse_chat_line, tail_log
from .commands import handle_chat_line
from .design_runs import run_build
from .image_runs import run_pixelart, run_statue
from .rcon import Rcon

logger = logging.getLogger("mcmcp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI-Builder-Minecraft")
    add = parser.add_argument
    add("--once", help="Run one build and exit")
    add("--player", help="Player name for position and messages")
    add("--image", help="Image URL or local file path")
    add("--size", type=int, default=config.MAX_SIDE, help=f"Max size when no --player (default {config.MAX_SIDE})")
    add("--scad", help="OpenSCAD file to use (skip the AI; needs --blocks)")
    add("--blocks", help="Blocks JSON file to use (skip the AI; needs --scad)")
    add("--ai", choices=["claude", "gemini"], help="AI for this run (offline runs default to gemini)")
    add("--best", action="store_true", help="Make two designs and keep the better one (about twice the AI usage); "
        "default: the !designbest setting with --player, off otherwise")
    add("--interior", help="With --scad/--blocks: furnish the inside with an optional review pass")
    add("--interior-reply", help="With --scad/--blocks: replay a saved interior reply (no AI call)")
    add("--schem", help="With --scad/--blocks: write a Sponge schematic")
    add("--pixelart", help="Image URL or file path for pixel art")
    add("--width", type=int, help="Width for pixel art")
    add("--statue", help="Image URL, file path, or mesh name for 3D statue")
    add("--model", help="Model name for 3D statue generation")
    add("--height", type=int, help="Statue height in blocks (default config.STATUE_HEIGHT)")
    add("--reference", help="Reference image URL or file path for statue AI check")
    add("--check", action="store_true", help="Turn on the AI check of a statue against its picture for this run")
    add("--mcp", action="store_true", help="Run as an MCP server over stdio (MCP mode)")
    args = parser.parse_args()
    if (args.scad is None) != (args.blocks is None):
        parser.error("--scad and --blocks go together")
    return args


def connect() -> Rcon:
    return Rcon(*config.rcon_settings())


def run_once(args: argparse.Namespace) -> None:
    """One design from the command line: for a player, or offline with preview images."""
    reply = offline.load_design_files(args.scad, args.blocks) if args.scad and args.blocks else None
    if args.player and args.interior is None and not args.interior_reply:
        run_build(
            connect(), args.player, args.once or "", image_url=args.image, reply=reply,
            ai=args.ai, best=True if args.best else None,
        )
    else:
        offline.run_offline_build(
            args.once or "", image_url=args.image, size=args.size, reply=reply, ai=args.ai, best=args.best,
            interior_request=args.interior, interior_reply=args.interior_reply, player=args.player,
            schem_file=args.schem,
        )


def serve() -> None:
    """The service: follows the server log and runs the chat commands."""
    rcon = connect()
    for what, command in (("builders", animate.kill_crew_command()), ("previews", ghost.kill_command())):
        try:
            rcon.command(command)  # left over from a crash
        except Exception as e:
            logger.warning("Couldn't remove leftover %s: %s", what, e)

    logger.info("Starting mcmcp service, tailing %s...", config.LOG_FILE)
    build_lock = threading.Lock()
    for line in tail_log(config.LOG_FILE):
        parsed = parse_chat_line(line)
        if parsed is None:
            continue
        try:
            handle_chat_line(*parsed, rcon, build_lock)
        except Exception:  # one bad command must not end the service
            logger.exception("Command failed: %s", parsed)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args()
    if args.mcp:
        from . import mcp_server

        mcp_server.run()
    elif args.pixelart and args.player:
        run_pixelart(connect(), args.player, args.pixelart, width=args.width)
    elif args.pixelart:
        offline.run_offline_pixelart(args.pixelart, width=args.width)
    elif args.statue and args.player:
        run_statue(
            connect(), args.player, args.statue, model=args.model, height=args.height,
            reference_url=args.reference, local_files=True,
        )
    elif args.statue:
        offline.run_offline_statue(
            args.statue, model=args.model, size=args.size, height=args.height, reference=args.reference,
            check=True if args.check else None,
        )
    elif args.once is not None or args.scad or (args.image and args.player):
        run_once(args)
    else:
        try:
            serve()
        except KeyboardInterrupt:
            logger.info("Service stopped by user.")


if __name__ == "__main__":
    main()
