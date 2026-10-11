"""Create the database tables.

Run with:  python -m app.db.init_db
"""

from app.config import get_settings
from app.db.connection import create_tables

if __name__ == "__main__":
    settings = get_settings()
    create_tables(settings.database_url)
    print("Database tables are ready.")
