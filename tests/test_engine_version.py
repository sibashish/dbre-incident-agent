from vectordb_rag_troubleshooting import VERSION_AMBIGUOUS, detect_engine_version


def test_version_found_in_common_phrasings():
    assert detect_engine_version("MySQL 8.0.35 replica lag keeps growing", "mysql") == "8.0.35"
    assert detect_engine_version("replica lag on mysql8", "mysql") == "8"
    assert detect_engine_version("pg_wal is filling the disk on PG16", "postgres") == "16"
    assert detect_engine_version("PostgreSQL 16.2 autovacuum is stuck", "postgres") == "16.2"
    assert detect_engine_version("Aurora MySQL, version 8.0 primary is slow", "mysql") == "8.0"


def test_no_version_named():
    assert detect_engine_version("pg_wal is filling the disk", "postgres") is None
    assert detect_engine_version("replica lag on the orders cluster", "mysql") is None
    assert detect_engine_version("MySQL ERROR 1205 lock wait timeout", "mysql") is None  # error code, not a version


def test_two_versions_are_ambiguous():
    assert detect_engine_version("primary MySQL 8.0.35, replica MySQL 5.7.44, lag growing", "mysql") == VERSION_AMBIGUOUS


def test_short_and_long_form_of_one_version_are_not_ambiguous():
    assert detect_engine_version("MySQL 8.0 upgrade, now on MySQL 8.0.35, lag growing", "mysql") == "8.0.35"


def test_unsupported_or_missing_engine_gives_none():
    assert detect_engine_version("Redis 7.2 latency spikes", "redis") is None
    assert detect_engine_version("MySQL 8.0 slow", None) is None
