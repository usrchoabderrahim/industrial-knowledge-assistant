import hashlib
import sqlite3
import zipfile

import pytest

from ieka.machine_data.load import CSV_NAME, load_ai4i
from ieka.machine_data.sql_tool import SqlError, open_readonly, run_query

HEADER = (
    "UDI,Product ID,Type,Air temperature [K],Process temperature [K],Rotational speed [rpm],"
    "Torque [Nm],Tool wear [min],Machine failure,TWF,HDF,PWF,OSF,RNF"
)
ROWS = [
    "1,M14860,M,298.1,308.6,1551,42.8,0,0,0,0,0,0,0",
    "2,L47181,L,298.2,308.7,1408,46.3,3,0,0,0,0,0,0",
    "3,L47182,L,298.1,308.5,1498,49.4,5,1,1,0,0,0,0",
    "4,H29424,H,298.3,308.9,1433,39.5,7,1,0,1,0,0,0",
]


def write_zip(folder, lines, name=CSV_NAME):
    path = folder / "ai4i2020.zip"
    # The real file starts with a UTF-8 byte order mark and uses CRLF line endings.
    content = "﻿" + "\r\n".join(lines) + "\r\n"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(name, content.encode("utf-8"))
    return path


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "machines.db"
    load_ai4i(write_zip(tmp_path, [HEADER, *ROWS]), path)
    return path


def digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Loading


def test_load_types_every_column_and_renames_with_units(db):
    result = run_query(db, "SELECT * FROM readings WHERE udi = 3")

    assert result.columns == (
        "udi",
        "product_id",
        "type",
        "air_temperature_k",
        "process_temperature_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
        "machine_failure",
        "tool_wear_failure",
        "heat_dissipation_failure",
        "power_failure",
        "overstrain_failure",
        "random_failure",
    )
    assert result.rows == ((3, "L47182", "L", 298.1, 308.5, 1498, 49.4, 5, 1, 1, 0, 0, 0, 0),)


def test_load_returns_the_row_count_and_replaces_an_old_database(tmp_path, db):
    assert load_ai4i(write_zip(tmp_path, [HEADER, *ROWS[:2]]), db) == 2

    assert run_query(db, "SELECT COUNT(*) FROM readings").rows == ((2,),)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["ai4i2020.zip", "machines.db"]


def test_an_unexpected_header_is_refused(tmp_path):
    zip_path = write_zip(tmp_path, [HEADER.replace("Torque [Nm]", "Torque"), *ROWS])

    with pytest.raises(ValueError, match="unexpected header"):
        load_ai4i(zip_path, tmp_path / "machines.db")


def test_a_bad_value_names_its_line(tmp_path):
    zip_path = write_zip(tmp_path, [HEADER, ROWS[0], ROWS[1].replace("1408", "fast")])

    with pytest.raises(ValueError, match="line 3"):
        load_ai4i(zip_path, tmp_path / "machines.db")
    assert not (tmp_path / "machines.db").exists()


def test_a_value_the_schema_forbids_leaves_the_old_database_alone(tmp_path, db):
    before = digest(db)
    zip_path = write_zip(tmp_path, [HEADER, ROWS[0].replace(",M,", ",X,")])

    with pytest.raises(ValueError, match="breaks the schema"):
        load_ai4i(zip_path, db)
    assert digest(db) == before
    assert sorted(path.name for path in tmp_path.iterdir()) == ["ai4i2020.zip", "machines.db"]


def test_a_zip_without_the_csv_is_refused(tmp_path):
    zip_path = write_zip(tmp_path, [HEADER], name="other.csv")

    with pytest.raises(ValueError, match=r"no ai4i2020\.csv inside"):
        load_ai4i(zip_path, tmp_path / "machines.db")


# Reading


def test_a_select_returns_columns_rows_and_the_sql(db):
    sql = "SELECT type, SUM(machine_failure) AS failures FROM readings GROUP BY type ORDER BY type"

    result = run_query(db, sql)

    assert result.sql == sql
    assert result.columns == ("type", "failures")
    assert result.rows == (("H", 1), ("L", 1), ("M", 0))
    assert result.truncated is False


def test_rows_beyond_the_limit_are_cut_and_flagged(db):
    result = run_query(db, "SELECT udi FROM readings ORDER BY udi", max_rows=3)

    assert result.rows == ((1,), (2,), (3,))
    assert result.truncated is True


def test_the_limit_is_not_flagged_when_exactly_reached(db):
    assert run_query(db, "SELECT udi FROM readings", max_rows=4).truncated is False


def test_a_query_that_runs_too_long_is_stopped(db):
    endless = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT max(x) FROM n"

    with pytest.raises(SqlError, match=r"stopped after 0\.2 s"):
        run_query(db, endless, timeout_seconds=0.2)


# Refusing


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM readings",
        "UPDATE readings SET type = 'L'",
        "INSERT INTO readings (udi) VALUES (99)",
        "DROP TABLE readings",
        "CREATE TABLE notes (text TEXT)",
        "ALTER TABLE readings ADD COLUMN note TEXT",
        "PRAGMA query_only = OFF",
        "ATTACH DATABASE 'other.db' AS other",
        "VACUUM",
        "SELECT 1; DROP TABLE readings",
    ],
)
def test_anything_but_reading_is_refused_and_changes_nothing(db, sql):
    before = digest(db)

    with pytest.raises(SqlError):
        run_query(db, sql)

    assert digest(db) == before
    assert run_query(db, "SELECT COUNT(*) FROM readings").rows == ((4,),)


def test_writes_fail_even_without_the_authorizer(db):
    """Defense in depth: the read-only file and PRAGMA query_only each stop a write."""
    connection = open_readonly(db)
    connection.set_authorizer(None)
    try:
        with pytest.raises(sqlite3.OperationalError, match=r"readonly|query_only"):
            connection.execute("DELETE FROM readings")
    finally:
        connection.close()


def test_a_syntax_error_is_reported_not_raised_raw(db):
    with pytest.raises(SqlError, match="syntax error"):
        run_query(db, "SELEC * FROM readings")


@pytest.mark.parametrize("sql", ["", "   "])
def test_an_empty_query_is_refused(db, sql):
    with pytest.raises(SqlError, match="empty query"):
        run_query(db, sql)


def test_a_missing_database_says_how_to_build_it(tmp_path):
    with pytest.raises(SqlError, match="ieka load-machines"):
        run_query(tmp_path / "machines.db", "SELECT 1")
    assert not (tmp_path / "machines.db").exists()
