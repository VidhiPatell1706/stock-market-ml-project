"""
PostgreSQL connection for the Stock Market ML Project.

IMPORTANT:
- pgAdmin is the GUI.
- Python connects to the PostgreSQL server.
- Update DB_PASSWORD with the password you created during PostgreSQL installation.
"""

from sqlalchemy import create_engine , text
from sqlalchemy.exc import SQLAlchemyError
db_user = "postgres"
db_password = "vidhi08"
db_host = "localhost"
db_port = "5432"
db_name = "stock_market_db"

# connection url
database_url = (
    f"postgresql+psycopg2://{db_user}:{db_password}"
    f"@{db_host}:{db_port}/{db_name}"
)

# create SQLAlchemyError engine
engine = create_engine(database_url)

def test_connection():
    """ test the connection to PostgreSQL."""
    try:
        with engine.connect() as connection:
            result = connection.execute(text("SELECT version();"))
            version = result.fetchone()[0]

            print("PostgreSQL connection successful!")
            print("Database:", db_name)
            print("Server:", f"{db_host}:{db_port}")
            print("PostgreSQL version:")
            print(version)

    except SQLAlchemyError as error:
        print("PostgreSQL connection failed.")
        print("Error:")
        print(error)


if __name__ == "__main__":
    test_connection()


