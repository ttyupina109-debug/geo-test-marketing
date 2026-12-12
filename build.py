"""Собирает архивы скила для загрузки: python build.py → dist/

dist/geo-test-marketing-claude.zip  — Claude.ai: Настройки → Capabilities → Skills → Upload skill
dist/geo-test-marketing-codex.zip   — Codex: распаковать в ~/.agents/skills/ (или .agents/skills/ в репозитории)
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SKILL = ROOT / "skills" / "geo-test-marketing"
DIST = ROOT / "dist"


def pack(target: Path, include_agents: bool) -> None:
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(SKILL.rglob("*")):
            if f.is_dir() or "__pycache__" in f.parts or f.suffix == ".pyc":
                continue
            rel = f.relative_to(SKILL.parent)
            if not include_agents and rel.parts[1] == "agents":
                continue
            z.write(f, rel.as_posix())


if __name__ == "__main__":
    DIST.mkdir(exist_ok=True)
    pack(DIST / "geo-test-marketing-claude.zip", include_agents=False)
    pack(DIST / "geo-test-marketing-codex.zip", include_agents=True)
    for p in sorted(DIST.glob("*.zip")):
        print(p.relative_to(ROOT), p.stat().st_size, "bytes")
