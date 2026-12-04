# RAG MCP upstream transport acceptance

The stdio knowledge bridge sends the RAG tenant credential only to the operator's configured RAG HTTP API. Apply the collection client's endpoint validation before constructing an HTTP client, including the discovery request. Preserve the HTTPS reverse-proxy base path and allow loopback HTTP for local installations.

For a private Compose network, permit remote HTTP only when the operator explicitly opts into plaintext transport for that bridge. Never follow redirects or inherit HTTP proxy/CA environment variables. Configuration errors must omit endpoint contents and credentials.

Validate the normal discovery, search and document-list entry points, the explicit Compose override, an HTTPS prefix and the default direct transport. Retain the existing role and feature checks.
