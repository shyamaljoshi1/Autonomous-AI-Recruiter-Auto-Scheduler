"""Bootstrap the database: run Alembic migrations, then seed the skill taxonomy.

    python -m backend.db.init_db            # migrate + seed
    python -m backend.db.init_db --no-seed  # migrate only
"""

import argparse
import logging

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import insert

from backend.config import PROJECT_ROOT, settings
from backend.db.models import SkillAlias
from backend.services.skill_taxonomy import iter_alias_rows

logger = logging.getLogger(__name__)


def migrate() -> None:
    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "migrations"))
    command.upgrade(cfg, "head")


def seed_skill_aliases() -> int:
    rows = [{"alias": a, "canonical_name": c} for a, c in dict(iter_alias_rows()).items()]
    engine = create_engine(settings.sqlalchemy_migration_url)
    try:
        with engine.begin() as conn:
            stmt = insert(SkillAlias).values(rows)
            stmt = stmt.on_conflict_do_update(
                index_elements=[SkillAlias.alias], set_={"canonical_name": stmt.excluded.canonical_name}
            )
            conn.execute(stmt)
    finally:
        engine.dispose()
    return len(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-seed", action="store_true")
    args = parser.parse_args()
    migrate()
    print("migrations: at head")
    if not args.no_seed:
        print(f"skill_aliases: upserted {seed_skill_aliases()} rows")


if __name__ == "__main__":
    main()
