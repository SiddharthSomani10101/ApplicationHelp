import sqlite3

from config import DATABASE_PATH


def get_user_preferences() -> dict[str, str]:
    initialize_preferences_table()
    with sqlite3.connect(DATABASE_PATH) as connection:
        row = connection.execute(
            "SELECT preference_text FROM user_preferences WHERE id = 1"
        ).fetchone()
    if row is None:
        raise RuntimeError("User preferences have not been saved.")
    return {"preference_text": row[0]}


def has_user_preferences() -> bool:
    initialize_preferences_table()
    with sqlite3.connect(DATABASE_PATH) as connection:
        return (
            connection.execute(
                "SELECT 1 FROM user_preferences WHERE id = 1"
            ).fetchone()
            is not None
        )


def initialize_preferences_table() -> None:
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS user_preferences (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                preference_text TEXT NOT NULL
            )
            """
        )


def save_user_preferences(preference_text: str) -> None:
    initialize_preferences_table()
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            INSERT INTO user_preferences (id, preference_text)
            VALUES (1, ?)
            ON CONFLICT(id) DO UPDATE SET preference_text = excluded.preference_text
            """,
            (preference_text,),
        )
