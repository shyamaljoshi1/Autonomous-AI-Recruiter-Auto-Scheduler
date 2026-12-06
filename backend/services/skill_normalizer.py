"""Skill normalizer: maps free-form skill strings onto canonical names via `skill_aliases`.

The alias map is loaded from the database once and cached in memory; if the DB is not
reachable (e.g. unit tests) the built-in seed taxonomy is used instead.
"""

import logging
import re
import threading

from backend.services.skill_taxonomy import TEXT_SCAN_DENYLIST, iter_alias_rows

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_alias_map: dict[str, str] | None = None
_scan_regex: re.Pattern | None = None


def clean_skill(raw: str) -> str:
    """Lowercase, trim, collapse whitespace and strip punctuation that isn't part of a
    skill name (keeps + # . / - inside tokens so 'c++', 'c#', 'node.js', 'ci/cd' survive)."""
    s = str(raw).lower().strip()
    s = re.sub(r"\(.*?\)", " ", s)  # 'python (advanced)' -> 'python'
    s = re.sub(r"[^\w+#./\- ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.rstrip(".-/ ").lstrip("-/ ")  # keep a leading '.' for '.net'
    return s


def _load_alias_map() -> dict[str, str]:
    mapping = {alias: canonical for alias, canonical in iter_alias_rows()}
    try:
        from sqlalchemy import select

        from backend.db.models import SkillAlias
        from backend.db.session import SessionLocal

        with SessionLocal() as db:
            rows = db.execute(select(SkillAlias.alias, SkillAlias.canonical_name)).all()
        mapping.update({a.lower(): c.lower() for a, c in rows})
    except Exception as exc:  # DB unreachable -> built-in taxonomy is still correct
        logger.warning("skill_aliases not loaded from DB, using built-in taxonomy: %s", exc)
    return mapping


def get_alias_map() -> dict[str, str]:
    global _alias_map
    if _alias_map is None:
        with _lock:
            if _alias_map is None:
                _alias_map = _load_alias_map()
    return _alias_map


def set_alias_map(mapping: dict[str, str]) -> None:
    """Override the cache (tests, or after seeding new aliases)."""
    global _alias_map, _scan_regex
    with _lock:
        _alias_map = {k.lower(): v.lower() for k, v in mapping.items()}
        _scan_regex = None


def invalidate_cache() -> None:
    global _alias_map, _scan_regex
    with _lock:
        _alias_map = None
        _scan_regex = None


def normalize_skill(raw: str) -> str | None:
    s = clean_skill(raw)
    if not s:
        return None
    amap = get_alias_map()
    for candidate in (s, s.replace(".", ""), s.replace("-", " "), s.replace(" ", "")):
        if candidate in amap:
            return amap[candidate]
    return s  # unknown skill: keep its cleaned form so SQL matching is still consistent


def normalize_skills(raw_skills) -> list[str]:
    """Return a deduplicated (order-preserving) list of canonical skills."""
    seen: dict[str, None] = {}
    for raw in raw_skills or []:
        # Allow 'Python, Docker / Kubernetes' style compound strings.
        for piece in re.split(r"[,;|\n]", str(raw)):
            canon = normalize_skill(piece)
            if canon:
                seen.setdefault(canon, None)
    return list(seen)


def _get_scan_regex() -> re.Pattern:
    global _scan_regex
    if _scan_regex is None:
        aliases = [a for a in get_alias_map() if a not in TEXT_SCAN_DENYLIST and len(a) > 1]
        aliases.sort(key=len, reverse=True)
        body = "|".join(re.escape(a) for a in aliases)
        _scan_regex = re.compile(rf"(?<![\w+#.])(?:{body})(?![\w+#])", re.IGNORECASE)
    return _scan_regex


def find_skills_in_text(text: str) -> list[str]:
    """Scan free text for known skills (used by the offline heuristic parser)."""
    amap = get_alias_map()
    found: dict[str, None] = {}
    for m in _get_scan_regex().finditer(text):
        canon = amap.get(m.group(0).lower())
        if canon:
            found.setdefault(canon, None)
    return list(found)
