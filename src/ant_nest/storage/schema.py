"""SQLite schema and migrations for ANT NEST.

Each migration is a complete SQL script applied inside an explicit
``BEGIN IMMEDIATE ... COMMIT`` block by :class:`ant_nest.storage.database.Database`.
The schema version is tracked with ``PRAGMA user_version``.
"""

from __future__ import annotations

SCHEMA_VERSION = 3

SCHEMA_V1_SQL = """
CREATE TABLE IF NOT EXISTS engine_leases (
    name TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    acquired_at TEXT NOT NULL,
    heartbeat_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS goals (
    id TEXT PRIMARY KEY,
    prompt TEXT NOT NULL,
    title TEXT NOT NULL,
    constraints_json TEXT NOT NULL DEFAULT '[]',
    acceptance_criteria_json TEXT NOT NULL DEFAULT '[]',
    priority INTEGER NOT NULL DEFAULT 50 CHECK (priority BETWEEN 0 AND 100),
    status TEXT NOT NULL CHECK (status IN (
        'planning','running','paused','finalizing','completed','failed','cancelled'
    )),
    budget_usd TEXT NOT NULL DEFAULT '0',
    token_budget INTEGER NOT NULL DEFAULT 0 CHECK (token_budget >= 0),
    allow_cloud_workers INTEGER NOT NULL DEFAULT 1 CHECK (allow_cloud_workers IN (0, 1)),
    plan_version INTEGER NOT NULL DEFAULT 0 CHECK (plan_version >= 0),
    pause_reason TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0 CHECK (cancel_requested IN (0, 1)),
    error_code TEXT,
    error_message TEXT,
    final_artifact_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_goals_status ON goals(status);
CREATE INDEX IF NOT EXISTS idx_goals_created_at ON goals(created_at);

CREATE TABLE IF NOT EXISTS plans (
    id TEXT PRIMARY KEY,
    goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
    version INTEGER NOT NULL CHECK (version >= 1),
    summary TEXT NOT NULL,
    model TEXT,
    raw_plan_json TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (goal_id, version)
);
CREATE INDEX IF NOT EXISTS idx_plans_goal_version ON plans(goal_id, version DESC);

CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
    plan_id TEXT REFERENCES plans(id) ON DELETE SET NULL,
    plan_key TEXT,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    acceptance_criteria_json TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 50 CHECK (priority BETWEEN 0 AND 100),
    complexity INTEGER NOT NULL DEFAULT 3 CHECK (complexity BETWEEN 1 AND 5),
    output_format TEXT NOT NULL DEFAULT 'markdown'
        CHECK (output_format IN ('markdown', 'text', 'json')),
    requested_tools_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN (
        'pending','ready','running','validating','retry_wait',
        'completed','failed','cancelled'
    )),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    max_attempts INTEGER NOT NULL DEFAULT 3 CHECK (max_attempts BETWEEN 1 AND 5),
    next_run_at TEXT,
    validation_feedback TEXT,
    error_code TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    CHECK (attempts <= max_attempts)
);
CREATE INDEX IF NOT EXISTS idx_tasks_goal_status ON tasks(goal_id, status);
CREATE INDEX IF NOT EXISTS idx_tasks_goal_priority ON tasks(goal_id, priority DESC);
CREATE INDEX IF NOT EXISTS idx_tasks_status_next_run ON tasks(status, next_run_at);

CREATE TABLE IF NOT EXISTS task_dependencies (
    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    depends_on_task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    position INTEGER NOT NULL DEFAULT 0 CHECK (position >= 0),
    PRIMARY KEY (task_id, depends_on_task_id),
    CHECK (task_id <> depends_on_task_id)
);
CREATE INDEX IF NOT EXISTS idx_task_deps_depends_on
    ON task_dependencies(depends_on_task_id);

CREATE TABLE IF NOT EXISTS task_runs (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
    worker_id TEXT NOT NULL UNIQUE,
    attempt_no INTEGER NOT NULL CHECK (attempt_no >= 1),
    status TEXT NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'succeeded', 'failed', 'cancelled', 'lost')),
    route TEXT CHECK (route IS NULL OR route IN ('local_small', 'local_strong', 'cloud')),
    provider TEXT,
    model TEXT,
    started_at TEXT NOT NULL,
    heartbeat_at TEXT NOT NULL,
    finished_at TEXT,
    error_code TEXT,
    error_message TEXT,
    UNIQUE (task_id, attempt_no)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_task_runs_one_running
    ON task_runs(task_id) WHERE status = 'running';
CREATE INDEX IF NOT EXISTS idx_task_runs_goal_status ON task_runs(goal_id, status);
CREATE INDEX IF NOT EXISTS idx_task_runs_task_attempt ON task_runs(task_id, attempt_no);

CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
    task_id TEXT REFERENCES tasks(id) ON DELETE CASCADE,
    run_id TEXT REFERENCES task_runs(id) ON DELETE SET NULL,
    kind TEXT NOT NULL CHECK (kind IN ('task_output', 'final')),
    title TEXT NOT NULL,
    media_type TEXT NOT NULL DEFAULT 'text/markdown',
    status TEXT NOT NULL CHECK (status IN (
        'draft', 'accepted', 'rejected', 'superseded', 'final'
    )),
    content TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_artifacts_goal_kind_status
    ON artifacts(goal_id, kind, status);
CREATE INDEX IF NOT EXISTS idx_artifacts_task_status ON artifacts(task_id, status);
CREATE INDEX IF NOT EXISTS idx_artifacts_run ON artifacts(run_id);

CREATE TABLE IF NOT EXISTS validations (
    id TEXT PRIMARY KEY,
    goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    run_id TEXT NOT NULL REFERENCES task_runs(id) ON DELETE CASCADE,
    artifact_id TEXT NOT NULL REFERENCES artifacts(id) ON DELETE CASCADE,
    attempt_no INTEGER NOT NULL CHECK (attempt_no >= 1),
    validator TEXT NOT NULL CHECK (validator IN ('contract', 'plugin', 'queen_review')),
    validator_name TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('approved', 'revise')),
    score INTEGER CHECK (score IS NULL OR score BETWEEN 0 AND 100),
    issues_json TEXT NOT NULL DEFAULT '[]',
    feedback TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_validations_task_created ON validations(task_id, created_at);
CREATE INDEX IF NOT EXISTS idx_validations_run ON validations(run_id);
CREATE INDEX IF NOT EXISTS idx_validations_artifact ON validations(artifact_id);

CREATE TABLE IF NOT EXISTS memory_entries (
    id TEXT PRIMARY KEY,
    goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
    task_id TEXT REFERENCES tasks(id) ON DELETE SET NULL,
    kind TEXT NOT NULL CHECK (kind IN ('constraint', 'decision', 'fact', 'note')),
    content TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'proposed'
        CHECK (status IN ('proposed', 'verified', 'superseded')),
    tags_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    verified_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_memory_goal_status ON memory_entries(goal_id, status);
CREATE INDEX IF NOT EXISTS idx_memory_task_status ON memory_entries(task_id, status);

CREATE TABLE IF NOT EXISTS llm_calls (
    id TEXT PRIMARY KEY,
    goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
    task_id TEXT REFERENCES tasks(id) ON DELETE SET NULL,
    run_id TEXT REFERENCES task_runs(id) ON DELETE SET NULL,
    purpose TEXT NOT NULL CHECK (purpose IN (
        'queen_plan','queen_plan_repair','worker_execute','queen_review','queen_synthesize'
    )),
    status TEXT NOT NULL CHECK (status IN ('succeeded', 'failed')),
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0 CHECK (input_tokens >= 0),
    cached_input_tokens INTEGER NOT NULL DEFAULT 0 CHECK (cached_input_tokens >= 0),
    output_tokens INTEGER NOT NULL DEFAULT 0 CHECK (output_tokens >= 0),
    reasoning_tokens INTEGER NOT NULL DEFAULT 0 CHECK (reasoning_tokens >= 0),
    total_tokens INTEGER NOT NULL DEFAULT 0 CHECK (total_tokens >= 0),
    api_cost_usd TEXT NOT NULL DEFAULT '0',
    compute_cost_usd TEXT NOT NULL DEFAULT '0',
    total_cost_usd TEXT NOT NULL DEFAULT '0',
    currency TEXT NOT NULL DEFAULT 'USD' CHECK (currency = 'USD'),
    price_snapshot_json TEXT,
    raw_usage_json TEXT,
    request_id TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    duration_ms INTEGER CHECK (duration_ms IS NULL OR duration_ms >= 0),
    error_code TEXT,
    error_message TEXT
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_goal_started ON llm_calls(goal_id, started_at);
CREATE INDEX IF NOT EXISTS idx_llm_calls_task_started ON llm_calls(task_id, started_at);
CREATE INDEX IF NOT EXISTS idx_llm_calls_run ON llm_calls(run_id);

CREATE TABLE IF NOT EXISTS budget_reservations (
    id TEXT PRIMARY KEY,
    goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
    task_id TEXT REFERENCES tasks(id) ON DELETE SET NULL,
    run_id TEXT REFERENCES task_runs(id) ON DELETE SET NULL,
    purpose TEXT NOT NULL CHECK (purpose IN (
        'queen_plan','queen_plan_repair','worker_execute','queen_review','queen_synthesize'
    )),
    amount_usd TEXT NOT NULL,
    amount_tokens INTEGER NOT NULL CHECK (amount_tokens >= 0),
    status TEXT NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'settled', 'released')),
    llm_call_id TEXT REFERENCES llm_calls(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_budget_reservations_goal_status
    ON budget_reservations(goal_id, status);
CREATE INDEX IF NOT EXISTS idx_budget_reservations_status_expires
    ON budget_reservations(status, expires_at);
"""

SCHEMA_V2_SQL = """
ALTER TABLE artifacts ADD COLUMN summary TEXT;

CREATE TABLE IF NOT EXISTS task_result_cache (
    cache_key TEXT PRIMARY KEY,
    task_key TEXT NOT NULL,
    context_hash TEXT NOT NULL,
    memory_context_json TEXT NOT NULL DEFAULT '[]',
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    params_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    last_hit_at TEXT,
    hit_count INTEGER NOT NULL DEFAULT 0 CHECK (hit_count >= 0)
);
CREATE INDEX IF NOT EXISTS idx_task_result_cache_expires
    ON task_result_cache(expires_at);
"""

SCHEMA_V3_SQL = """
ALTER TABLE goals ADD COLUMN execution_mode TEXT NOT NULL DEFAULT 'legacy';
ALTER TABLE goals ADD COLUMN api_call_budget INTEGER NOT NULL DEFAULT 0
    CHECK (api_call_budget >= 0);
ALTER TABLE llm_calls ADD COLUMN attempt_no INTEGER NOT NULL DEFAULT 1
    CHECK (attempt_no >= 1);

CREATE TABLE IF NOT EXISTS api_call_usage (
    goal_id TEXT PRIMARY KEY REFERENCES goals(id) ON DELETE CASCADE,
    used INTEGER NOT NULL DEFAULT 0 CHECK (used >= 0),
    updated_at TEXT NOT NULL
);
"""

# version -> migration SQL script. Append new versions; never edit old migrations.
MIGRATIONS: dict[int, str] = {
    1: SCHEMA_V1_SQL,
    2: SCHEMA_V2_SQL,
    3: SCHEMA_V3_SQL,
}
