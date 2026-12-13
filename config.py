"""Load the experiment defaults from config.toml."""

from pathlib import Path
import tomllib

CONFIG_FILE = Path(__file__).with_name("config.toml")
with CONFIG_FILE.open("rb") as file:
    CONFIG = tomllib.load(file)

DEFAULT_WORKERS = CONFIG["execution"]["workers"] or None
RESULTS_DIR = Path(CONFIG["execution"]["results_dir"])


def sweep(section):
    """Return a demand sweep from its starting value, increment and count."""
    values = CONFIG[section]
    return tuple(values["start"] + values["step"] * index
                 for index in range(values["count"]))
