"""Tenant-scoped durable agent/workflow checkpoint store.

No executable graph, Python callables or gateway secrets are serialized.
SQLite and PostgreSQL share transactionally safe compare-and-swap revisions.
"""
from dataclasses import dataclass
from datetime import UTC, datetime
import json
import re
import secrets

from rags import postgres
from rags.registry import CapabilityError
from rags.storage import Store

IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
MAX_STATE_BYTES = 256 * 1024


class CheckpointBudgetExceeded(ValueError):
    """A valid JSON checkpoint cannot fit within the durable state budget."""


SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_runs (
 tenant TEXT NOT NULL,run_id TEXT NOT NULL,kind TEXT NOT NULL,
 revision INTEGER NOT NULL,status TEXT NOT NULL,fingerprint TEXT NOT NULL,
 state TEXT NOT NULL,updated_at TEXT NOT NULL,
 PRIMARY KEY(tenant,run_id)
);
CREATE INDEX IF NOT EXISTS agent_runs_status ON agent_runs(tenant,status,updated_at);
CREATE TABLE IF NOT EXISTS agent_messages (
 tenant TEXT NOT NULL,session_id TEXT NOT NULL,sequence INTEGER NOT NULL,
 role TEXT NOT NULL,body TEXT NOT NULL,
 evidence_ids TEXT NOT NULL DEFAULT '[]',created_at TEXT NOT NULL,
 PRIMARY KEY(tenant,session_id,sequence)
);
CREATE INDEX IF NOT EXISTS agent_messages_recent ON agent_messages(tenant,session_id,sequence);
CREATE TABLE IF NOT EXISTS agent_observations (
 tenant TEXT NOT NULL,session_id TEXT NOT NULL,digest TEXT NOT NULL,
 fact TEXT NOT NULL,source_id TEXT NOT NULL,confidence TEXT NOT NULL,
 expires_at TEXT NOT NULL,updated_at TEXT NOT NULL,
 PRIMARY KEY(tenant,session_id,digest)
);
CREATE INDEX IF NOT EXISTS agent_observations_ttl ON agent_observations(tenant,session_id,expires_at);
"""


def _id(value: str, field: str) -> str:
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ValueError(f"Invalid {field} identifier")
    return value


def encode_checkpoint_state(value: dict) -> str:
    """Validate and encode the same bounded JSON stored by every transition."""
    if not isinstance(value, dict):
        raise ValueError("Checkpoint state must be a JSON object")
    try:
        data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Checkpoint state must contain JSON-safe values") from exc
    if len(data.encode("utf-8")) > MAX_STATE_BYTES:
        raise CheckpointBudgetExceeded("Checkpoint state exceeds storage budget")
    return data


def _when() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


@dataclass(frozen=True)
class Checkpoint:
    tenant: str
    run_id: str
    kind: str
    revision: int
    status: str
    fingerprint: str
    state: dict
    updated_at: str

    def public(self) -> dict:
        state = dict(self.state)
        if self.kind == "agent" and isinstance(state.get("messages"), list):
            state["messages"] = [{key: value for key, value in message.items()
                                  if key != "reasoning_content"}
                                 for message in state["messages"]]
        return {"run_id": self.run_id, "kind": self.kind, "revision": self.revision,
                "status": self.status, "updated_at": self.updated_at,
                "state": state}


class StateStore:
    def __init__(self, store: Store):
        self.store = store
        with store.connect() as db:
            if store.is_postgres:
                postgres.lock_mutation(db, "agent_schema", "global")
            db.executescript(SCHEMA)
            # Upgrade already-initialized SQLite/PostgreSQL agent databases,
            # without rewriting or reclassifying any existing conversation.
            fields = {row["name"] for row in db.execute("PRAGMA table_info(agent_messages)")}
            if "evidence_ids" not in fields:
                db.execute("ALTER TABLE agent_messages ADD COLUMN "
                           "evidence_ids TEXT NOT NULL DEFAULT '[]'")

    @staticmethod
    def _read(row) -> Checkpoint:
        data = dict(row)
        data["state"] = json.loads(data["state"])
        return Checkpoint(**data)

    def create(self, tenant: str, *, kind: str, fingerprint: str, state: dict,
               status: str = "running") -> Checkpoint:
        _id(tenant, "tenant")
        if kind not in {"agent", "workflow"}:
            raise ValueError("Unknown run type")
        if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
            raise ValueError("Invalid workflow/agent fingerprint")
        encoded = encode_checkpoint_state(state)
        identifier = secrets.token_hex(16)
        updated = _when()
        with self.store.connect() as db:
            db.execute("INSERT INTO agent_runs "
                       "(tenant,run_id,kind,revision,status,fingerprint,state,updated_at) "
                       "VALUES(?,?,?,?,?,?,?,?)",
                       (tenant, identifier, kind, 0, status, fingerprint, encoded, updated))
        return Checkpoint(tenant, identifier, kind, 0, status, fingerprint, state, updated)

    def get(self, tenant: str, run_id: str) -> Checkpoint | None:
        _id(tenant, "tenant")
        _id(run_id, "run")
        with self.store.connect() as db:
            row = db.execute("SELECT * FROM agent_runs WHERE tenant=? AND run_id=?",
                             (tenant, run_id)).fetchone()
        return self._read(row) if row is not None else None

    @staticmethod
    def _check_transition(row, fingerprint, expected_revision, history_turn):
        if row is None:
            raise CapabilityError("not_found", "Run not found", 404)
        if row["fingerprint"] != fingerprint:
            raise CapabilityError("definition_mismatch", "Run definition has changed", 409)
        if row["revision"] != expected_revision:
            raise CapabilityError("revision_conflict", "Run checkpoint is stale", 409)
        if row["status"] in {"completed", "failed", "stopped"}:
            raise CapabilityError("run_terminal", "Terminal run cannot be resumed", 409)
        if history_turn is not None and row["kind"] != "agent":
            raise ValueError("Only native agent completions can finalize conversation history")

    def update(self, tenant: str, run_id: str, *, expected_revision: int,
               fingerprint: str, status: str, state: dict,
               history_turn: object | None = None) -> Checkpoint:
        _id(tenant, "tenant")
        _id(run_id, "run")
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("Invalid checkpoint revision")
        if status not in {"running", "waiting_for_approval", "needs_resume",
                          "completed", "failed", "stopped"}:
            raise ValueError("Invalid state transition target")
        if history_turn is not None:
            from rags.agents.memory import HistoryTurn
            if not isinstance(history_turn, HistoryTurn) or status != "completed":
                raise ValueError("History finalization requires a completed agent turn")
        encoded = encode_checkpoint_state(state)
        now = _when()
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if self.store.is_postgres:
                postgres.lock_mutation(db, "agent_run", tenant, run_id)
            row = db.execute("SELECT kind,revision,fingerprint,status FROM agent_runs "
                             "WHERE tenant=? AND run_id=?", (tenant, run_id)).fetchone()
            self._check_transition(row, fingerprint, expected_revision, history_turn)
            cursor = db.execute(
                "UPDATE agent_runs SET revision=?,status=?,state=?,updated_at=? "
                "WHERE tenant=? AND run_id=? AND revision=?",
                (expected_revision + 1, status, encoded, now, tenant, run_id, expected_revision),
            )
            if cursor.rowcount != 1:
                raise CapabilityError("revision_conflict", "Concurrent checkpoint update", 409)
            if history_turn is not None:
                history_turn.append_in_transaction(db, tenant, is_postgres=self.store.is_postgres)
        return Checkpoint(tenant, run_id, row["kind"], expected_revision + 1, status,
                          fingerprint, state, now)

    def terminate(self, checkpoint: Checkpoint, *, fingerprint: str,
                  status: str, **diagnostics) -> Checkpoint:
        """Finish from the last saved state without dropping data to fit a reason.

        Exact-limit legacy checkpoints may have no room for new diagnostics.
        Their terminal status still persists with the original JSON unchanged.
        Only size failures take this path; CAS, definition and storage errors
        retain their usual behavior.
        """
        if status not in {"failed", "stopped"}:
            raise ValueError("Abort transitions require failed or stopped status")
        arguments = {"expected_revision": checkpoint.revision, "fingerprint": fingerprint,
                     "status": status}
        try:
            return self.update(checkpoint.tenant, checkpoint.run_id, **arguments,
                               state={**checkpoint.state, **diagnostics})
        except CheckpointBudgetExceeded:
            return self.update(checkpoint.tenant, checkpoint.run_id, **arguments, state=checkpoint.state)
