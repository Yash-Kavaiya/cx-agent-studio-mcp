#!/usr/bin/env python3
"""
CX Agent Studio MCP Server
===========================
A FastMCP server providing full CRUD access to Google Cloud's
Customer Engagement Suite (CES) Agent Studio API (v1beta).

Service endpoint: ces.googleapis.com
Auth: OAuth 2.0 / Application Default Credentials
Scope: https://www.googleapis.com/auth/cloud-platform

Resource hierarchy:
  projects/{project}/locations/{location}/apps/{app}/...
    ├── agents
    ├── changelogs
    ├── conversations
    ├── deployments
    ├── evaluationDatasets   (v1beta)
    ├── evaluationRuns       (v1beta)
    ├── evaluations          (v1beta)
    │   └── results          (v1beta)
    ├── examples
    ├── guardrails
    ├── sessions
    ├── tools
    ├── toolsets
    ├── versions
    └── scheduledEvaluationRuns (v1beta)
  projects/{project}/locations/{location}/operations
"""

import json
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import httpx
from google.auth import default as google_auth_default
from google.auth.transport.requests import Request as GoogleAuthRequest
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict, Field

# ──────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────
API_BASE = "https://ces.googleapis.com/v1beta"
SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]
DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100
USER_AGENT = "cx-agent-studio-mcp/1.0"

# ──────────────────────────────────────────────────────────
# Auth helper
# ──────────────────────────────────────────────────────────

def _get_access_token() -> str:
    """Obtain an access token via Application Default Credentials."""
    creds, _ = google_auth_default(scopes=SCOPES)
    creds.refresh(GoogleAuthRequest())
    return creds.token


# ──────────────────────────────────────────────────────────
# HTTP client helpers
# ──────────────────────────────────────────────────────────

async def _request(
    method: str,
    path: str,
    *,
    body: Optional[Dict[str, Any]] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Make an authenticated request to the CES API.

    Args:
        method: HTTP method (GET, POST, PATCH, DELETE).
        path: Full resource path appended to API_BASE.
        body: JSON request body.
        params: Query parameters.

    Returns:
        Parsed JSON response dict.
    """
    token = _get_access_token()
    url = f"{API_BASE}/{path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }
    # Strip None values from params
    if params:
        params = {k: v for k, v in params.items() if v is not None}

    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.request(
            method, url, headers=headers, json=body, params=params
        )
        resp.raise_for_status()
        if resp.status_code == 204 or not resp.content:
            return {"status": "success"}
        return resp.json()


def _handle_api_error(e: Exception) -> str:
    """Return a human-readable, actionable error string."""
    if isinstance(e, httpx.HTTPStatusError):
        code = e.response.status_code
        try:
            detail = e.response.json().get("error", {}).get("message", "")
        except Exception:
            detail = e.response.text[:500]
        messages = {
            400: f"Bad request – {detail}",
            401: "Authentication failed. Refresh your credentials or check GOOGLE_APPLICATION_CREDENTIALS.",
            403: f"Permission denied – ensure the caller has the required IAM roles. {detail}",
            404: f"Resource not found – verify the resource path is correct. {detail}",
            409: f"Conflict – the resource may already exist. {detail}",
            429: "Rate limit exceeded. Back off and retry.",
        }
        return f"Error ({code}): {messages.get(code, detail)}"
    if isinstance(e, httpx.TimeoutException):
        return "Error: Request timed out after 120 s. Try again or reduce payload."
    return f"Error: {type(e).__name__}: {e}"


def _parent(project: str, location: str) -> str:
    return f"projects/{project}/locations/{location}"


def _app_name(project: str, location: str, app_id: str) -> str:
    return f"projects/{project}/locations/{location}/apps/{app_id}"


# ──────────────────────────────────────────────────────────
# Lifespan (placeholder for future persistent resources)
# ──────────────────────────────────────────────────────────

@asynccontextmanager
async def app_lifespan():
    yield {}


# ──────────────────────────────────────────────────────────
# FastMCP Server
# ──────────────────────────────────────────────────────────

mcp = FastMCP("cx_agent_studio_mcp", lifespan=app_lifespan)


# ══════════════════════════════════════════════════════════
#  SHARED INPUT MODELS
# ══════════════════════════════════════════════════════════

class ProjectLocation(BaseModel):
    """Base input with project + location."""
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    project: str = Field(..., description="GCP project ID (e.g. 'my-project-123')", min_length=1)
    location: str = Field(default="global", description="Location (e.g. 'global', 'us-central1')")


class AppRef(ProjectLocation):
    """Reference to a specific App."""
    app_id: str = Field(..., description="App ID", min_length=1)


class PageParams(BaseModel):
    """Pagination parameters."""
    page_size: Optional[int] = Field(default=DEFAULT_PAGE_SIZE, description="Max results per page", ge=1, le=MAX_PAGE_SIZE)
    page_token: Optional[str] = Field(default=None, description="Page token from previous response")


class ListAppsInput(ProjectLocation, PageParams):
    """List apps in a project/location."""
    filter: Optional[str] = Field(default=None, description="Optional API filter expression")


class CreateAppInput(ProjectLocation):
    """Create a new App."""
    app_id: Optional[str] = Field(default=None, description="Desired App ID (server-generated if omitted)")
    display_name: str = Field(..., description="Human-readable display name", min_length=1)
    body: Optional[Dict[str, Any]] = Field(default=None, description="Full App resource body (JSON). Include agentConfig, modelSettings, etc.")


class GetAppInput(AppRef):
    pass


class PatchAppInput(AppRef):
    update_mask: Optional[str] = Field(default=None, description="Comma-separated field mask (e.g. 'displayName,agentConfig')")
    body: Dict[str, Any] = Field(..., description="Partial App resource with fields to update")


class DeleteAppInput(AppRef):
    pass


class ExportAppInput(AppRef):
    """Export an App to a transferable format."""
    environment: Optional[str] = Field(default=None, description="Environment to export (e.g. 'draft', 'published')")


class ImportAppInput(ProjectLocation):
    """Import an App from exported data."""
    body: Dict[str, Any] = Field(..., description="Import request body with app data")


# ── Agents ──
class AgentRef(AppRef):
    agent_id: str = Field(..., description="Agent ID", min_length=1)


class ListAgentsInput(AppRef, PageParams):
    pass


class CreateAgentInput(AppRef):
    agent_id: Optional[str] = Field(default=None, description="Desired Agent ID")
    body: Dict[str, Any] = Field(..., description="Agent resource body")


class PatchAgentInput(AgentRef):
    update_mask: Optional[str] = Field(default=None, description="Field mask")
    body: Dict[str, Any] = Field(..., description="Partial Agent resource")


# ── Generic sub-resource models ──
class SubResourceRef(AppRef):
    """Generic reference to a sub-resource under an App."""
    resource_id: str = Field(..., description="Sub-resource ID", min_length=1)


class ListSubResourceInput(AppRef, PageParams):
    filter: Optional[str] = Field(default=None, description="Optional filter")


class CreateSubResourceInput(AppRef):
    resource_id: Optional[str] = Field(default=None, description="Desired ID (server-generated if omitted)")
    body: Dict[str, Any] = Field(..., description="Resource body (JSON)")


class PatchSubResourceInput(SubResourceRef):
    update_mask: Optional[str] = Field(default=None, description="Field mask")
    body: Dict[str, Any] = Field(..., description="Partial resource body")


# ── Sessions ──
class RunSessionInput(AppRef):
    """Run a conversational session turn."""
    session_id: Optional[str] = Field(default=None, description="Existing session ID to continue, or omit to start new")
    user_input: str = Field(..., description="User message text", min_length=1)
    body: Optional[Dict[str, Any]] = Field(default=None, description="Full runSession request body for advanced options (overrides user_input if set)")


class GenerateChatTokenInput(AppRef):
    """Generate an auth token for the chat widget."""
    pass


# ── Tool execution ──
class ExecuteToolInput(AppRef):
    """Execute a tool directly outside a session."""
    tool_name: str = Field(..., description="Fully-qualified tool name or ID")
    input_params: Optional[Dict[str, Any]] = Field(default=None, description="Tool input parameters")


class RetrieveToolSchemaInput(AppRef):
    """Retrieve the schema for app tools."""
    tool_ids: Optional[List[str]] = Field(default=None, description="Specific tool IDs, or omit for all")


# ── Versions ──
class RestoreVersionInput(AppRef):
    version_id: str = Field(..., description="Version ID to restore")


# ── Conversations ──
class BatchDeleteConversationsInput(AppRef):
    conversation_ids: List[str] = Field(..., description="List of conversation IDs to delete", min_length=1)


class GenerateEvaluationFromConversationInput(AppRef):
    conversation_id: str = Field(..., description="Conversation ID to generate evaluation from")


# ── Evaluations (v1beta) ──
class RunEvaluationInput(AppRef):
    body: Dict[str, Any] = Field(..., description="Evaluation run configuration body")


class TestPersonaVoiceInput(AppRef):
    body: Dict[str, Any] = Field(..., description="Persona voice test configuration")


class ImportEvaluationsInput(AppRef):
    body: Dict[str, Any] = Field(..., description="Evaluations import data")


# ── Operations ──
class OperationRef(ProjectLocation):
    operation_id: str = Field(..., description="Operation ID")


class ListOperationsInput(ProjectLocation, PageParams):
    filter: Optional[str] = Field(default=None, description="Filter expression")


# ══════════════════════════════════════════════════════════
#  TOOL IMPLEMENTATIONS
# ══════════════════════════════════════════════════════════

# ────────────────── LOCATIONS ──────────────────

@mcp.tool(
    name="ces_get_location",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def ces_get_location(params: ProjectLocation) -> str:
    """Get metadata about a GCP location for the CES service."""
    try:
        result = await _request("GET", f"{_parent(params.project, params.location)}")
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_list_locations",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def ces_list_locations(params: ProjectLocation) -> str:
    """List available locations for the CES service in a project."""
    try:
        result = await _request("GET", f"projects/{params.project}/locations")
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


# ────────────────── APPS ──────────────────

@mcp.tool(
    name="ces_create_app",
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def ces_create_app(params: CreateAppInput) -> str:
    """Create a new CX Agent Studio App.

    Apps are the top-level resource containing agents, tools, guardrails, etc.
    """
    try:
        body = params.body or {}
        if "displayName" not in body:
            body["displayName"] = params.display_name
        qp = {}
        if params.app_id:
            qp["appId"] = params.app_id
        result = await _request(
            "POST", f"{_parent(params.project, params.location)}/apps",
            body=body, params=qp or None,
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_get_app",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def ces_get_app(params: GetAppInput) -> str:
    """Get details of a specific CX Agent Studio App."""
    try:
        result = await _request("GET", _app_name(params.project, params.location, params.app_id))
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_list_apps",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def ces_list_apps(params: ListAppsInput) -> str:
    """List all CX Agent Studio Apps in a project/location."""
    try:
        qp = {"pageSize": params.page_size, "pageToken": params.page_token, "filter": params.filter}
        result = await _request("GET", f"{_parent(params.project, params.location)}/apps", params=qp)
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_patch_app",
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def ces_patch_app(params: PatchAppInput) -> str:
    """Update (patch) an existing CX Agent Studio App."""
    try:
        qp = {"updateMask": params.update_mask} if params.update_mask else None
        result = await _request(
            "PATCH", _app_name(params.project, params.location, params.app_id),
            body=params.body, params=qp,
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_delete_app",
    annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
)
async def ces_delete_app(params: DeleteAppInput) -> str:
    """Delete a CX Agent Studio App and all its sub-resources."""
    try:
        result = await _request("DELETE", _app_name(params.project, params.location, params.app_id))
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_export_app",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def ces_export_app(params: ExportAppInput) -> str:
    """Export an App to a transferable format for backup or migration."""
    try:
        body: Dict[str, Any] = {}
        if params.environment:
            body["environment"] = params.environment
        result = await _request(
            "POST", f"{_app_name(params.project, params.location, params.app_id)}:exportApp",
            body=body,
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_import_app",
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def ces_import_app(params: ImportAppInput) -> str:
    """Import an App from previously exported data."""
    try:
        result = await _request(
            "POST", f"{_parent(params.project, params.location)}/apps:importApp",
            body=params.body,
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


# ────────────────── SESSIONS (Runtime) ──────────────────

@mcp.tool(
    name="ces_run_session",
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def ces_run_session(params: RunSessionInput) -> str:
    """Run a conversational session turn – the primary runtime method.

    This replaces Dialogflow CX's detectIntent/matchIntent pattern.
    Send user input and receive the agent's response.
    """
    try:
        if params.body:
            body = params.body
        else:
            body = {"userInput": {"text": params.user_input}}
            if params.session_id:
                body["sessionId"] = params.session_id
        result = await _request(
            "POST", f"{_app_name(params.project, params.location, params.app_id)}/sessions:runSession",
            body=body,
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_generate_chat_token",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def ces_generate_chat_token(params: GenerateChatTokenInput) -> str:
    """Generate an authentication token for the web chat widget."""
    try:
        result = await _request(
            "POST", f"{_app_name(params.project, params.location, params.app_id)}/sessions:generateChatToken",
            body={},
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


# ────────────────── TOOL EXECUTION ──────────────────

@mcp.tool(
    name="ces_execute_tool",
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def ces_execute_tool(params: ExecuteToolInput) -> str:
    """Execute a tool directly outside of a session context."""
    try:
        body: Dict[str, Any] = {"tool": params.tool_name}
        if params.input_params:
            body["inputParameters"] = params.input_params
        result = await _request(
            "POST", f"{_app_name(params.project, params.location, params.app_id)}:executeTool",
            body=body,
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_retrieve_tool_schema",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def ces_retrieve_tool_schema(params: RetrieveToolSchemaInput) -> str:
    """Retrieve the schema definitions for tools in an App."""
    try:
        body: Dict[str, Any] = {}
        if params.tool_ids:
            body["toolIds"] = params.tool_ids
        result = await _request(
            "POST", f"{_app_name(params.project, params.location, params.app_id)}:retrieveToolSchema",
            body=body,
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


# ────────────────── AGENTS ──────────────────

@mcp.tool(
    name="ces_create_agent",
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def ces_create_agent(params: CreateAgentInput) -> str:
    """Create a new Agent within an App."""
    try:
        qp = {"agentId": params.agent_id} if params.agent_id else None
        result = await _request(
            "POST", f"{_app_name(params.project, params.location, params.app_id)}/agents",
            body=params.body, params=qp,
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_get_agent",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def ces_get_agent(params: AgentRef) -> str:
    """Get details of a specific Agent."""
    try:
        result = await _request(
            "GET", f"{_app_name(params.project, params.location, params.app_id)}/agents/{params.agent_id}"
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_list_agents",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def ces_list_agents(params: ListAgentsInput) -> str:
    """List all Agents in an App."""
    try:
        qp = {"pageSize": params.page_size, "pageToken": params.page_token}
        result = await _request(
            "GET", f"{_app_name(params.project, params.location, params.app_id)}/agents",
            params=qp,
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_patch_agent",
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def ces_patch_agent(params: PatchAgentInput) -> str:
    """Update (patch) an existing Agent."""
    try:
        qp = {"updateMask": params.update_mask} if params.update_mask else None
        result = await _request(
            "PATCH", f"{_app_name(params.project, params.location, params.app_id)}/agents/{params.agent_id}",
            body=params.body, params=qp,
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_delete_agent",
    annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
)
async def ces_delete_agent(params: AgentRef) -> str:
    """Delete an Agent from an App."""
    try:
        result = await _request(
            "DELETE", f"{_app_name(params.project, params.location, params.app_id)}/agents/{params.agent_id}"
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


# ══════════════════════════════════════════════════════════
#  GENERIC SUB-RESOURCE CRUD FACTORY
# ══════════════════════════════════════════════════════════
# The following resources share identical CRUD patterns:
#   tools, toolsets, guardrails, examples, deployments,
#   evaluationDatasets, evaluations, scheduledEvaluationRuns,
#   versions, changelogs (read-only), conversations, evaluationRuns (read-only)

def _register_crud_tools(
    resource_name: str,
    resource_label: str,
    *,
    has_create: bool = True,
    has_patch: bool = True,
    has_delete: bool = True,
    has_list: bool = True,
    has_get: bool = True,
    id_param_name: str = "resource_id",
    create_id_query_param: Optional[str] = None,
    extra_list_description: str = "",
    extra_create_description: str = "",
):
    """Register standard CRUD MCP tools for an App sub-resource."""

    path_segment = resource_name  # e.g. "tools", "guardrails"

    if has_list:
        @mcp.tool(
            name=f"ces_list_{resource_name}",
            annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        )
        async def _list(params: ListSubResourceInput, _seg=path_segment, _label=resource_label) -> str:
            f"""List all {_label} in an App. {extra_list_description}"""
            try:
                qp = {"pageSize": params.page_size, "pageToken": params.page_token, "filter": params.filter}
                result = await _request(
                    "GET", f"{_app_name(params.project, params.location, params.app_id)}/{_seg}", params=qp
                )
                return json.dumps(result, indent=2)
            except Exception as e:
                return _handle_api_error(e)
        _list.__name__ = f"ces_list_{resource_name}"
        _list.__doc__ = f"List all {resource_label} in an App. {extra_list_description}"

    if has_get:
        @mcp.tool(
            name=f"ces_get_{resource_name.rstrip('s') if resource_name.endswith('s') and not resource_name.endswith('ss') else resource_name}",
            annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        )
        async def _get(params: SubResourceRef, _seg=path_segment, _label=resource_label) -> str:
            f"""Get a specific {_label} by ID."""
            try:
                result = await _request(
                    "GET", f"{_app_name(params.project, params.location, params.app_id)}/{_seg}/{params.resource_id}"
                )
                return json.dumps(result, indent=2)
            except Exception as e:
                return _handle_api_error(e)
        singular = resource_name.rstrip('s') if resource_name.endswith('s') and not resource_name.endswith('ss') else resource_name
        _get.__name__ = f"ces_get_{singular}"
        _get.__doc__ = f"Get a specific {resource_label} by ID."

    if has_create:
        @mcp.tool(
            name=f"ces_create_{resource_name.rstrip('s') if resource_name.endswith('s') and not resource_name.endswith('ss') else resource_name}",
            annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        )
        async def _create(params: CreateSubResourceInput, _seg=path_segment, _label=resource_label, _qp=create_id_query_param) -> str:
            f"""Create a new {_label} in an App. {extra_create_description}"""
            try:
                qp = None
                if params.resource_id and _qp:
                    qp = {_qp: params.resource_id}
                result = await _request(
                    "POST", f"{_app_name(params.project, params.location, params.app_id)}/{_seg}",
                    body=params.body, params=qp,
                )
                return json.dumps(result, indent=2)
            except Exception as e:
                return _handle_api_error(e)
        singular = resource_name.rstrip('s') if resource_name.endswith('s') and not resource_name.endswith('ss') else resource_name
        _create.__name__ = f"ces_create_{singular}"
        _create.__doc__ = f"Create a new {resource_label} in an App. {extra_create_description}"

    if has_patch:
        @mcp.tool(
            name=f"ces_patch_{resource_name.rstrip('s') if resource_name.endswith('s') and not resource_name.endswith('ss') else resource_name}",
            annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        )
        async def _patch(params: PatchSubResourceInput, _seg=path_segment, _label=resource_label) -> str:
            f"""Update (patch) an existing {_label}."""
            try:
                qp = {"updateMask": params.update_mask} if params.update_mask else None
                result = await _request(
                    "PATCH", f"{_app_name(params.project, params.location, params.app_id)}/{_seg}/{params.resource_id}",
                    body=params.body, params=qp,
                )
                return json.dumps(result, indent=2)
            except Exception as e:
                return _handle_api_error(e)
        singular = resource_name.rstrip('s') if resource_name.endswith('s') and not resource_name.endswith('ss') else resource_name
        _patch.__name__ = f"ces_patch_{singular}"
        _patch.__doc__ = f"Update (patch) an existing {resource_label}."

    if has_delete:
        @mcp.tool(
            name=f"ces_delete_{resource_name.rstrip('s') if resource_name.endswith('s') and not resource_name.endswith('ss') else resource_name}",
            annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
        )
        async def _delete(params: SubResourceRef, _seg=path_segment, _label=resource_label) -> str:
            f"""Delete a {_label} from an App."""
            try:
                result = await _request(
                    "DELETE", f"{_app_name(params.project, params.location, params.app_id)}/{_seg}/{params.resource_id}"
                )
                return json.dumps(result, indent=2)
            except Exception as e:
                return _handle_api_error(e)
        singular = resource_name.rstrip('s') if resource_name.endswith('s') and not resource_name.endswith('ss') else resource_name
        _delete.__name__ = f"ces_delete_{singular}"
        _delete.__doc__ = f"Delete a {resource_label} from an App."


# ── Register all sub-resource CRUD tools ──

_register_crud_tools("tools", "Tools", create_id_query_param="toolId",
                      extra_create_description="Supports 12 tool types: OpenAPI, DataStore, Python, MCP, GoogleSearch, Integration, ClientFunction, Salesforce, ServiceNow, FileSearch, Widget, System.")
_register_crud_tools("toolsets", "Toolsets", create_id_query_param="toolsetId")
_register_crud_tools("guardrails", "Guardrails", create_id_query_param="guardrailId")
_register_crud_tools("examples", "Examples", create_id_query_param="exampleId")
_register_crud_tools("deployments", "Deployments", create_id_query_param="deploymentId")
_register_crud_tools("versions", "Versions", create_id_query_param="versionId", has_patch=False)
_register_crud_tools("changelogs", "Changelogs", has_create=False, has_patch=False, has_delete=False)
_register_crud_tools("conversations", "Conversations", has_create=False, has_patch=False)
_register_crud_tools("evaluationDatasets", "Evaluation Datasets (v1beta)", create_id_query_param="evaluationDatasetId")
_register_crud_tools("evaluationRuns", "Evaluation Runs (v1beta)", has_create=False, has_patch=False)
_register_crud_tools("evaluations", "Evaluations (v1beta)", create_id_query_param="evaluationId")
_register_crud_tools("scheduledEvaluationRuns", "Scheduled Evaluation Runs (v1beta)", create_id_query_param="scheduledEvaluationRunId")


# ── Evaluation Results (nested under evaluations) ──

class EvalResultRef(AppRef):
    evaluation_id: str = Field(..., description="Parent evaluation ID")
    result_id: str = Field(..., description="Evaluation result ID")


class ListEvalResultsInput(AppRef, PageParams):
    evaluation_id: str = Field(..., description="Parent evaluation ID")


@mcp.tool(
    name="ces_list_evaluation_results",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def ces_list_evaluation_results(params: ListEvalResultsInput) -> str:
    """List results for a specific Evaluation (v1beta)."""
    try:
        qp = {"pageSize": params.page_size, "pageToken": params.page_token}
        result = await _request(
            "GET",
            f"{_app_name(params.project, params.location, params.app_id)}/evaluations/{params.evaluation_id}/results",
            params=qp,
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_get_evaluation_result",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def ces_get_evaluation_result(params: EvalResultRef) -> str:
    """Get a specific Evaluation Result by ID (v1beta)."""
    try:
        result = await _request(
            "GET",
            f"{_app_name(params.project, params.location, params.app_id)}/evaluations/{params.evaluation_id}/results/{params.result_id}",
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_delete_evaluation_result",
    annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
)
async def ces_delete_evaluation_result(params: EvalResultRef) -> str:
    """Delete a specific Evaluation Result (v1beta)."""
    try:
        result = await _request(
            "DELETE",
            f"{_app_name(params.project, params.location, params.app_id)}/evaluations/{params.evaluation_id}/results/{params.result_id}",
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


# ── Toolset special method ──

@mcp.tool(
    name="ces_retrieve_toolset_tools",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def ces_retrieve_toolset_tools(params: SubResourceRef) -> str:
    """Retrieve the resolved tools for a specific Toolset."""
    try:
        result = await _request(
            "POST",
            f"{_app_name(params.project, params.location, params.app_id)}/toolsets/{params.resource_id}:retrieveTools",
            body={},
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


# ── Version restore ──

@mcp.tool(
    name="ces_restore_version",
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def ces_restore_version(params: RestoreVersionInput) -> str:
    """Restore an App to a previously saved Version."""
    try:
        result = await _request(
            "POST",
            f"{_app_name(params.project, params.location, params.app_id)}/versions/{params.version_id}:restore",
            body={},
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


# ── Conversation special methods ──

@mcp.tool(
    name="ces_batch_delete_conversations",
    annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
)
async def ces_batch_delete_conversations(params: BatchDeleteConversationsInput) -> str:
    """Batch delete multiple conversations from an App."""
    try:
        body = {"names": [
            f"{_app_name(params.project, params.location, params.app_id)}/conversations/{cid}"
            for cid in params.conversation_ids
        ]}
        result = await _request(
            "POST",
            f"{_app_name(params.project, params.location, params.app_id)}/conversations:batchDelete",
            body=body,
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_generate_evaluation_from_conversation",
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def ces_generate_evaluation_from_conversation(params: GenerateEvaluationFromConversationInput) -> str:
    """Generate an Evaluation from a conversation history (v1beta)."""
    try:
        result = await _request(
            "POST",
            f"{_app_name(params.project, params.location, params.app_id)}/conversations/{params.conversation_id}:generateEvaluation",
            body={},
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


# ── App-level evaluation methods ──

@mcp.tool(
    name="ces_run_evaluation",
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def ces_run_evaluation(params: RunEvaluationInput) -> str:
    """Run an evaluation against an App (v1beta)."""
    try:
        result = await _request(
            "POST",
            f"{_app_name(params.project, params.location, params.app_id)}:runEvaluation",
            body=params.body,
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_import_evaluations",
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def ces_import_evaluations(params: ImportEvaluationsInput) -> str:
    """Import evaluations into an App (v1beta)."""
    try:
        result = await _request(
            "POST",
            f"{_app_name(params.project, params.location, params.app_id)}:importEvaluations",
            body=params.body,
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_test_persona_voice",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def ces_test_persona_voice(params: TestPersonaVoiceInput) -> str:
    """Test a persona voice configuration for an App (v1beta)."""
    try:
        result = await _request(
            "POST",
            f"{_app_name(params.project, params.location, params.app_id)}:testPersonaVoice",
            body=params.body,
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


# ────────────────── OPERATIONS ──────────────────

@mcp.tool(
    name="ces_list_operations",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def ces_list_operations(params: ListOperationsInput) -> str:
    """List long-running operations in a project/location."""
    try:
        qp = {"pageSize": params.page_size, "pageToken": params.page_token, "filter": params.filter}
        result = await _request(
            "GET", f"{_parent(params.project, params.location)}/operations", params=qp
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_get_operation",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def ces_get_operation(params: OperationRef) -> str:
    """Get the status of a long-running operation."""
    try:
        result = await _request(
            "GET", f"{_parent(params.project, params.location)}/operations/{params.operation_id}"
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_cancel_operation",
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def ces_cancel_operation(params: OperationRef) -> str:
    """Cancel a long-running operation."""
    try:
        result = await _request(
            "POST", f"{_parent(params.project, params.location)}/operations/{params.operation_id}:cancel",
            body={},
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


@mcp.tool(
    name="ces_delete_operation",
    annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
)
async def ces_delete_operation(params: OperationRef) -> str:
    """Delete a long-running operation record."""
    try:
        result = await _request(
            "DELETE", f"{_parent(params.project, params.location)}/operations/{params.operation_id}"
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return _handle_api_error(e)


# ══════════════════════════════════════════════════════════
#  ENTRYPOINT
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    mcp.run()
