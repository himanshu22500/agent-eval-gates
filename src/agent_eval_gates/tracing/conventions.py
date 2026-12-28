"""The tracing contract: every attribute name agent-eval-gates reads or writes.

Names follow the OpenTelemetry GenAI semantic conventions (``gen_ai.*``) and
the MCP conventions (``mcp.*``) wherever one exists. Where none exists yet, the
attribute lives under ``aeg.*`` and is listed here, so the contract is in one
place. See ``docs/tracing-contract.md`` for the span tree.

Span tree for one agent run::

    invoke_agent {agent}                 INTERNAL  gen_ai.operation.name=invoke_agent
    ├── chat {model}                     CLIENT    gen_ai.operation.name=chat
    ├── retrieval {source}               CLIENT    gen_ai.operation.name=retrieval
    ├── execute_tool {tool}              INTERNAL  gen_ai.operation.name=execute_tool
    └── execute_tool {tool}  (MCP)       CLIENT    aeg.tool.transport=mcp
        └── MCP send tools/call {tool}   CLIENT    (mcp SDK)
            └── tools/call {tool}        SERVER    (mcp SDK, other process)
                └── execute_tool {tool}  INTERNAL  aeg.mcp.side=server
"""

from __future__ import annotations

# --- gen_ai.* (OpenTelemetry GenAI semantic conventions) ------------------- #
OPERATION = "gen_ai.operation.name"
PROVIDER = "gen_ai.provider.name"
REQUEST_MODEL = "gen_ai.request.model"
RESPONSE_MODEL = "gen_ai.response.model"
USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
AGENT_NAME = "gen_ai.agent.name"
AGENT_ID = "gen_ai.agent.id"
AGENT_VERSION = "gen_ai.agent.version"
CONVERSATION_ID = "gen_ai.conversation.id"
SYSTEM_INSTRUCTIONS = "gen_ai.system_instructions"
INPUT_MESSAGES = "gen_ai.input.messages"
OUTPUT_MESSAGES = "gen_ai.output.messages"
TOOL_NAME = "gen_ai.tool.name"
TOOL_TYPE = "gen_ai.tool.type"
TOOL_DESCRIPTION = "gen_ai.tool.description"
TOOL_CALL_ID = "gen_ai.tool.call.id"
TOOL_CALL_ARGUMENTS = "gen_ai.tool.call.arguments"
TOOL_CALL_RESULT = "gen_ai.tool.call.result"
RETRIEVAL_QUERY = "gen_ai.retrieval.query.text"
RETRIEVAL_DOCUMENTS = "gen_ai.retrieval.documents"
DATA_SOURCE_ID = "gen_ai.data_source.id"
EVALUATION_NAME = "gen_ai.evaluation.name"
EVALUATION_SCORE_VALUE = "gen_ai.evaluation.score.value"
EVALUATION_SCORE_LABEL = "gen_ai.evaluation.score.label"
EVALUATION_EXPLANATION = "gen_ai.evaluation.explanation"
EVALUATION_RESULT_EVENT = "gen_ai.evaluation.result"  # span event, one per score

# gen_ai.operation.name values.
OP_INVOKE_AGENT = "invoke_agent"
OP_CHAT = "chat"
OP_EXECUTE_TOOL = "execute_tool"
OP_RETRIEVAL = "retrieval"

# --- mcp.* / rpc (OpenTelemetry MCP semantic conventions) ------------------ #
MCP_METHOD = "mcp.method.name"
MCP_SESSION_ID = "mcp.session.id"
MCP_PROTOCOL_VERSION = "mcp.protocol.version"
JSONRPC_REQUEST_ID = "jsonrpc.request.id"
ERROR_TYPE = "error.type"
SERVICE_NAME = "service.name"

# --- aeg.* (no semantic convention yet) ------------------------------------ #
AEG_INPUT = "aeg.input"  # an agent run's input, JSON
AEG_OUTPUT = "aeg.output"  # an agent run's output, JSON
AEG_ENVIRONMENT = "aeg.environment"  # what an agent run left behind, JSON
AEG_TOOL_TRANSPORT = "aeg.tool.transport"  # "local" | "mcp"
AEG_MCP_SERVER = "aeg.mcp.server.name"
AEG_MCP_SIDE = "aeg.mcp.side"  # "client" | "server"
AEG_LLM_PURPOSE = "aeg.llm.purpose"  # "agent" | "judge" | "fix" | ...
AEG_COST_USD = "aeg.usage.cost_usd"
AEG_RETRIEVAL_COUNT = "aeg.retrieval.count"
AEG_EVAL_RUN_ID = "aeg.eval.run_id"
AEG_EVAL_CASE_ID = "aeg.eval.case_id"
AEG_EVAL_DATASET = "aeg.eval.dataset"
AEG_EVAL_PASSED = "aeg.eval.passed"  # bool on the eval case's root span
AEG_EVAL_CACHED = "aeg.eval.cached"  # the agent run came from the cache
AEG_EVAL_ATTEMPT = "aeg.eval.attempt"  # 1-based attempt number, with --repeats

TRANSPORT_LOCAL = "local"
TRANSPORT_MCP = "mcp"
