# Use RAGs as a managed MCP knowledge source

RAGs owns documents, indexes, retrieval and source authorization. The companion
[Agentic System](https://github.com/MasterLKH180cm/agentic-system) owns external
MCP connection management, tool grants, workflow execution and the **MCP
Connections** UI. Both services keep their existing, separate authentication
and databases.

| Responsibility | Service |
| --- | --- |
| Ingest, update and retrieve documents | RAGs HTTP API |
| Expose `search_knowledge` and `list_knowledge_documents` | RAGs stdio MCP bridge |
| Configure approved executable/endpoint and upstream credential references | Agentic deployment operator |
| Create connections, discover tools, grant subjects and disable access | Agentic MCP management API/UI |
| Plan and execute `mcp.call`, preserve revisions and enforce approvals | Agentic API and worker |

The managed integration does not add an HTTP/SSE MCP endpoint to RAGs. It also
does not import external tools into the RAG native agent's Python `ToolRegistry`.
That agent retains its existing model-routing, tool and approval contracts.

## 1. Prepare the HTTP service and MCP executable

Start the authenticated RAG HTTP service and install the RAGs package with its
`mcp` extra in the environment that will run `python -m rags.mcp_server`.
Keep all other selected extras when preparing that environment.

The Agentic API runs discovery and the Agentic worker executes calls. Therefore
the **same absolute executable path, installed RAGs package and MCP dependencies
must be available in both processes' environments**. A Python environment in a
separate RAG container is not automatically available in either Agentic container.
For containers, build/install the client environment into both API and worker
images or mount a deliberately prepared compatible environment at the same path.
Use a reachable RAG service address: `127.0.0.1` inside a container refers to that
container, while the supplied combined Compose network uses `http://rags:8000`.
The bridge uses HTTPS for remote services by default and preserves a reverse proxy's
base path, for example `https://rag.example.com/company/rag`. Localhost and loopback
IPs support HTTP. An operator running the bridge on a trusted private network can
set `RAGS_MCP_ALLOW_INSECURE_HTTP=true` in the bridge environment. This sends the
RAG tenant bearer in plaintext on that network. Existing private HTTP targets
need this opt-in when upgrading. URL userinfo, query strings and fragments are rejected.

The bridge connects directly to its configured API or HTTPS reverse proxy. It
uses HTTPX's default certificate trust store and ignores ambient forward-proxy
and CA environment variables, including `HTTP_PROXY`, `HTTPS_PROXY`,
`ALL_PROXY`, `SSL_CERT_FILE` and `SSL_CERT_DIR`. Redirects are disabled.

The stdio subprocess is a protocol bridge. It does not start the RAG HTTP server,
and it must not contain a general-purpose shell command selected by an end user.

## 2. Bind one RAG tenant credential to one approved target

The RAG credential fixes the upstream tenant. An Agentic connection's subjects
cannot change that tenant by supplying tool arguments. Use a separate target and
upstream credential for every tenant-specific RAG source; explicitly match its
`allowed_tenants` to the corresponding Agentic tenant. Granting several Agentic
tenants the same target deliberately shares that target's upstream identity.

For retrieval without generation, the RAG bearer needs `rags:read`, `rags:query`
and `rags:mcp`. Assign the dedicated API-key role **`mcp_reader`**, which grants
exactly these three scopes, or issue an OAuth2 introspected token with exactly
these scopes. On the **RAG HTTP service**, register the dedicated credential and
its role through the existing configuration:

```bash
export RAGS_KEYS_JSON='{"REPLACE_WITH_TENANT_A_MCP_KEY":"tenant-a"}'
export RAGS_KEY_ROLES_JSON='{"REPLACE_WITH_TENANT_A_MCP_KEY":["mcp_reader"]}'
```

Include every configured key in both maps if the service also has separate
ingestion or administrator credentials. A missing role map gives legacy keys
admin-equivalent permissions; explicit roles are required for this least-privilege
setup. Ordinary `reader` keys keep their existing HTTP read/query permissions
and do not gain MCP access.

`mcp_reader` can list and retrieve knowledge with `generate:false`, while
document writes/deletion/reindexing, administrator access, original-image
downloads, native-agent operations and model generation remain unauthorized.
Strategies that require a generation model also remain unauthorized even when
`generate:false`. The extractive provider does not invoke a model and retains
its existing permission behavior. Upstream token issuance/refresh remains the
deployment's responsibility; the management UI stores no token values.

Set the following **Agentic** operator configuration in both API and worker
deployments. Replace the executable and service address with actual reachable
paths/addresses. Supply the referenced secret through the deployment environment.

```json
{
  "rag-tenant-a": {
    "label": "Tenant A knowledge",
    "config_version": 1,
    "transport": "stdio",
    "allowed_tenants": ["tenant-a"],
    "command": "/opt/agentic/.venv/bin/python",
    "args": ["-m", "rags.mcp_server"],
    "env": {
      "RAGS_URL": "http://rags:8000",
      "RAGS_MCP_ALLOW_INSECURE_HTTP": "true"
    },
    "env_refs": {
      "RAGS_API_KEY": "RAG_TENANT_A_MCP_TOKEN"
    },
    "tools": {
      "search_knowledge": {"read_only": true, "idempotent": true},
      "list_knowledge_documents": {"read_only": true, "idempotent": true}
    },
    "timeout_seconds": 15
  }
}
```

This JSON is the value of `AGENT_MCP_TARGETS_JSON`. The process environment
variable `RAG_TENANT_A_MCP_TOKEN` holds the raw API key/access token, without a
`Bearer ` prefix; the bridge constructs the Authorization header. Neither URLs,
executables nor credentials are accepted in tenant connection definitions.
`config_version` is an operator-controlled trust revision: increase it when an
upstream account, credential authority or behavior changes without changing the
target's other settings, then restart both Agentic API and worker. Actual secret
values are not included in workflow fingerprints.

## 3. Create and grant the connection in Agentic

Agentic's `mcp_client` feature defaults on, with **no approved targets and no
MCP administrator credential by default**. Explicitly provision an `mcp_admin`
identity or `AGENT_MCP_ADMIN_KEYS_JSON` mapping for the configured tenant.
Administrator, requester and approver API keys are distinct.

1. With the intended requester credential, read `GET /mcp/capabilities` and copy
   its `subject`. A requester has `mcp:use`, but still needs connection and tool
   grants; that scope does not grant access to every target.
2. In the Agentic UI's **MCP Connections** panel, use the MCP administrator
   credential, load connections and select the approved `rag-tenant-a` target.
3. Create a connection such as `knowledge`, initially disabled, and add the
   requester subject to its connection allowlist.
4. Discover the tools. Discovery only initializes the MCP session and lists its
   tools; it does not execute a knowledge query or enable a tool.
5. Enable the required tools and add the requester subject to each tool's
   allowlist. Save and enable the connection. Empty subject lists deny access;
   `*` deliberately grants all subjects in the authenticated tenant.

Management operations require `mcp:manage`; ordinary requesters cannot grant
themselves access. Tool annotations are informational. The operator's approved
target policy supplies the read-only/idempotent ceiling. The UI and JSON
import/export call the same revision-checked management API.

For API examples and the full connection/import schema, use the companion
[MCP management guide](https://github.com/MasterLKH180cm/agentic-system/blob/master/docs/MCP_MANAGEMENT.md).

## 4. Execute retrieval through a workflow

Submit this body to the **Agentic** `POST /workflows` endpoint with the granted
requester credential. Its API and worker must already be running.

```json
{
  "goal": "Find the session timeout policy",
  "steps": [
    {
      "id": "knowledge",
      "tool": "mcp.call",
      "args": {
        "connection_id": "knowledge",
        "tool": "search_knowledge",
        "arguments": {
          "question": "What is the session timeout?",
          "mode": "sparse",
          "top_k": 3,
          "generate": false
        }
      }
    }
  ]
}
```

`generate:false` asks RAGs for retrieval evidence. Agentic snapshots the approved
connection revision, tool schema and operator trust contract, then rechecks them
before dispatch. It preserves MCP output under an external-tool result and
marks its provenance. The existing `rag.search` tool retains Agentic's specialized
typed retrieval/admission contract; generic `mcp.call` output does not inherit a
calibrated admission claim from remote metadata.

## 5. Apply changes without restarting the wrong service

| Change | Application behavior |
| --- | --- |
| Connection/tool subject grants, enable/disable and deletion | Atomic Agentic database revision; subsequent and queued calls recheck it without restarting API/worker |
| Rediscovery or switching the approved target | Advances revision and clears tool grants; review the catalog and explicitly grant tools again |
| Agentic target command, URL, tenant ceiling, tool trust policy or credential reference | Restart Agentic API and worker with the same operator configuration |
| Upstream account/credential authority changes behind the same reference | Increase target `config_version` and restart both Agentic processes |
| RAG feature flags, authentication settings or model configuration | Follow the existing RAG restart and, where applicable, reindex procedure |

Configuration is hot-read from durable state, with optimistic revision checks;
there is no filesystem watcher or arbitrary Python module reload. Previously
queued or approval-gated calls cannot silently adopt a changed MCP revision.
An external call already dispatched may still finish, and revocation cannot undo
an external effect. Removing an identity's role/API key affects new authenticated
requests; revoke its MCP grants or disable the connection to stop queued calls.

## Validation

The companion
[managed RAG MCP acceptance script](https://github.com/MasterLKH180cm/agentic-system/blob/master/tests/e2e_managed_rag_mcp.py)
starts a real RAG HTTP service, the actual `rags.mcp_server` subprocess, the
Agentic API and an independent worker. It verifies discovery, granted retrieval
with a known synthetic source, cross-tenant denial and hot revocation of a queued
call without restarting the worker. It writes
`reports/testing/managed-rag-mcp.json` in the Agentic checkout. This offline
SQLite acceptance flow does not claim hosted-model quality or production
capacity; PostgreSQL and protocol transport contracts have separate test gates.

### Search an explicit document snapshot

The optional `as_of` argument on `search_knowledge` accepts an ISO 8601 timestamp with a timezone. Use the same field in a direct `POST /query` request. For example, these MCP tool arguments request the authorized price list at midnight in Taipei.

```json
{"question":"Which price list applied?","mode":"hybrid","top_k":3,"generate":false,"as_of":"2025-07-01T00:00:00+08:00"}
```

The result echoes the instant as `2025-06-30T16:00:00.000000+00:00`. A local document citation includes the selected revision's `valid_from` and `valid_to`. A null end denotes an open interval. Historical MCP and federated calls require the upstream RAG service to confirm the same requested instant. Messages that only mention a date use the service's current default snapshot. Collection records have their own version identifiers and do not offer this document history.
