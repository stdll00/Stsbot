"""Character profiles shared by collection, training, evaluation and replay."""

from dataclasses import dataclass
from pathlib import Path

DEFAULT = "ironclad"
SEARCH_CHARACTERS = ("defect", "watcher", "silent")


@dataclass(frozen=True)
class Profile:
    name: str
    player_class: str
    teacher: str | None = None

    def directory(self, base: Path):
        # Preserve the original Ironclad paths and isolate all new artifacts.
        return base if self.name == DEFAULT else base / self.name

    def teacher_dir(self):
        if not self.teacher:
            raise ValueError(f"No teacher registered for {self.name}. Use tune --from-scratch.")
        return Path("models") / self.teacher

    def check(self, archive):
        # Untagged checkpoints and demonstrations predate other characters.
        actual = str(archive.get("character", DEFAULT))
        if actual != self.name:
            raise ValueError(f"Character mismatch: expected {self.name}, found {actual}")


PROFILES = {
    p.name: p
    for p in (
        Profile("ironclad", "IRONCLAD", "pi3c10"),
        Profile("silent", "THE_SILENT"),
        Profile("defect", "DEFECT"),
        Profile("watcher", "WATCHER"),
    )
}
