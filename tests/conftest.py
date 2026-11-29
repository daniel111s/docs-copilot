"""Shared fixtures. Database fixtures are only used by tests marked `integration`."""

from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.rows import TupleRow

from docs_copilot.config import get_settings


@pytest.fixture(scope="session")
def test_database_url() -> Iterator[str]:
    """Create a throwaway database next to the dev one and drop it after the test session.

    Tests call `reset=True`, which drops tables. Running them in a separate database means they
    can never wipe the data that was ingested into the development database.
    """
    dev_url = get_settings().database_url
    test_db_name = f"{conninfo_to_dict(dev_url)['dbname']}_test"
    admin_url = make_conninfo(dev_url, dbname="postgres")

    with psycopg.connect(admin_url, autocommit=True) as admin:
        admin.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(test_db_name)))
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(test_db_name)))

    yield make_conninfo(dev_url, dbname=test_db_name)

    with psycopg.connect(admin_url, autocommit=True) as admin:
        admin.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(test_db_name)))


@pytest.fixture
def db_connection(test_database_url: str) -> Iterator[psycopg.Connection[TupleRow]]:
    """A connection to the throwaway database. Each test starts from the schema it sets up."""
    with psycopg.connect(test_database_url) as connection:
        yield connection
