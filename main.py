"""Application entry point.

python main.py                     run a new simulation of the default scenario
python main.py --scenario NAME     run a new simulation of config/scenarios/NAME.json
python main.py --resume ID         continue a simulation from the database
python main.py --inject ID --event NAME [--at-round N] [--targets AGENT ...]
                                   add config/events/NAME.json to a simulation, even while
                                   it is running in another terminal
Add --rounds N to pause after N rounds. Ctrl+C also pauses.
"""

import argparse
import logging
import sqlite3
import sys
from pathlib import Path

from llm import LLMClient, LLMError
from simulator import ConfigError, create_simulation, inject_event, load_settings, run_simulation
from storage import Storage, StorageError

ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "config"

log = logging.getLogger("main")


def run(args: argparse.Namespace) -> None:
    settings = load_settings(CONFIG_DIR / "settings.json")
    logging.getLogger().setLevel(settings["log_level"])

    storage = Storage(ROOT / settings["database_path"])
    if args.inject:
        try:
            inject_event(
                storage, CONFIG_DIR, args.inject, args.event, args.at_round, args.targets
            )
        finally:
            storage.close()
        return

    client = LLMClient()
    try:
        if args.resume:
            simulation_id = args.resume
        else:
            scenario_id = args.scenario or settings.get("default_scenario")
            if not scenario_id:
                raise ConfigError("no --scenario given and settings.json has no default_scenario")
            simulation_id = create_simulation(storage, CONFIG_DIR, scenario_id, settings).id
        simulation = run_simulation(
            storage, simulation_id, client.chat, settings["max_parallel_agents"], args.rounds
        )
    finally:
        client.close()
        storage.close()

    log.info("World state: %s", simulation.world_state)
    if simulation.status == "PAUSED":
        log.info("Continue with: python main.py --resume %s", simulation.id)


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-agent simulation engine")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--scenario", help="scenario to start (file name without .json)")
    group.add_argument("--resume", metavar="ID", help="simulation to continue")
    parser.add_argument("--rounds", metavar="N", type=_positive, help="pause after N rounds")
    group.add_argument("--inject", metavar="ID", help="simulation to add an event to")
    parser.add_argument("--event", metavar="NAME", help="event to inject (file name without .json)")
    parser.add_argument("--at-round", metavar="N", type=_positive, help="default: the next round")
    parser.add_argument("--targets", metavar="AGENT", nargs="+", help="agent ids; default: from file")
    args = parser.parse_args()
    if bool(args.inject) != bool(args.event):
        parser.error("--inject and --event must be used together")
    if not args.inject and (args.at_round or args.targets):
        parser.error("--at-round and --targets only work with --inject")
    if args.inject and args.rounds:
        parser.error("--rounds does not work with --inject")

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        run(args)
    except (ConfigError, StorageError, LLMError, sqlite3.Error) as error:
        log.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
