-- 004_cited.sql: cited cases from each judgment's References zone (design,
-- Future Improvements, "Citation data"). One row per printed entry of the
-- Era D "Case Law Cited" list or the Era C "Case Law Reference" table, in
-- printed order. The target judgment is not stored: it is resolved at read
-- time by joining scr_norm / neutral_norm to `aliases` in the same index
-- version, so a cited case links as soon as the judgment it names is loaded.
-- Filled by the loader (cited/<year>.parquet) or, for an existing version,
-- by `nyaya-build cited-backfill --version <id>`.

CREATE TABLE cited_cases (
    index_version text NOT NULL REFERENCES index_versions (id) ON DELETE CASCADE,
    path          text NOT NULL,      -- the citing judgment
    ordinal       integer NOT NULL,   -- 0-based, printed order
    case_name     text,               -- null in Era C (the table prints citations only)
    citation      text NOT NULL,      -- as printed, whitespace collapsed
    scr_norm      text,               -- e.g. scr:2010:10:1002 (aliases.alias_norm, kind 'scr')
    neutral_norm  text,               -- e.g. insc:2021:96 (kind 'neutral')
    treatment     text,               -- lowercase, e.g. 'relied on', 'referred to'
    para          text,               -- Era C "Para 27" -> '27'
    PRIMARY KEY (index_version, path, ordinal)
);

-- "cited by" lookups: which judgments cite this SCR citation
CREATE INDEX cited_cases_scr ON cited_cases (index_version, scr_norm);
