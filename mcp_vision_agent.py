import json
import re

from langchain.agents import AgentExecutor
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool, Tool
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from lfx.base.agents.agent import LCToolsAgentComponent
from lfx.base.agents.events import ExceptionWithMessageError
from lfx.components.helpers import CurrentDateComponent
from lfx.components.langchain_utilities.tool_calling import ToolCallingAgentComponent
from lfx.components.models_and_agents.memory import MemoryComponent
from lfx.custom.custom_component.component import get_component_toolkit
from lfx.field_typing.range_spec import RangeSpec
from lfx.helpers.base_model import build_model_from_schema
from lfx.inputs.inputs import BoolInput, SecretStrInput
from lfx.io import (
    IntInput,
    MessageTextInput,
    MultilineInput,
    Output,
    SliderInput,
    TableInput,
)
from lfx.log.logger import logger
from lfx.memory import astore_message
from lfx.schema.data import Data
from lfx.schema.dotdict import dotdict
from lfx.schema.message import Message
from lfx.schema.table import EditMode

# 数据库中标识工具调用消息的特殊 sender_name
_TOOL_CALL_REQUEST = "__tool_call_request__"
_TOOL_CALL_RESPONSE = "__tool_call_response__"


def set_advanced_true(component_input):
    component_input.advanced = True
    return component_input


class AgentComponent(ToolCallingAgentComponent):
    display_name: str = "MCP Vision Agent"
    description: str = "Define the agent's instructions, then enter a task to complete using tools."
    documentation: str = "https://docs.langflow.org/agents"
    icon = "bot"
    beta = False
    name = "Agent"

    memory_inputs = [set_advanced_true(component_input) for component_input in MemoryComponent().inputs]

    inputs = [
        MessageTextInput(
            name="base_url",
            display_name="Base URL",
            info="The base URL of the OpenAI-compatible API endpoint (e.g., https://api.openai.com/v1).",
            value="https://api.openai.com/v1",
            required=True,
        ),
        MessageTextInput(
            name="model_name",
            display_name="Model Name",
            info="The name of the model to use (e.g., gpt-4o, llama3:8b).",
            value="gpt-4o",
            required=True,
        ),
        SecretStrInput(
            name="api_key",
            display_name="API Key",
            info="The API key for authentication. Leave empty for endpoints that don't require one.",
            required=False,
        ),
        SliderInput(
            name="temperature",
            display_name="Temperature",
            value=1.0,
            info="Controls randomness in responses.",
            range_spec=RangeSpec(min=0, max=1, step=0.01),
            advanced=False,
            show=False,
        ),
        MultilineInput(
            name="system_prompt",
            display_name="Agent Instructions",
            info="System Prompt: Initial instructions and context provided to guide the agent's behavior.",
            value="You are a helpful assistant that can use tools to answer questions and perform tasks.",
            advanced=False,
        ),
        MessageTextInput(
            name="context_id",
            display_name="Context ID",
            info="The context ID of the chat. Adds an extra layer to the local memory.",
            value="",
            advanced=True,
        ),
        IntInput(
            name="n_messages",
            display_name="Number of Chat History Messages",
            value=100,
            info="Number of chat history messages to retrieve.",
            advanced=True,
            show=True,
        ),
        BoolInput(
            name="persist_tool_history",
            display_name="Persist Tool Call History",
            info=(
                "When enabled, every tool call (request + response) is saved to chat history. "
                "This allows the agent to remember what tools were called and what they returned "
                "across conversation turns, without re-calling them."
            ),
            value=True,
            advanced=False,
        ),
        MultilineInput(
            name="format_instructions",
            display_name="Output Format Instructions",
            info="Generic Template for structured output formatting. Valid only with Structured response.",
            value=(
                "You are an AI that extracts structured JSON objects from unstructured text. "
                "Use a predefined schema with expected types (str, int, float, bool, dict). "
                "Extract ALL relevant instances that match the schema - if multiple patterns exist, capture them all. "
                "Fill missing or ambiguous values with defaults: null for missing values. "
                "Remove exact duplicates but keep variations that have different field values. "
                "Always return valid JSON in the expected format, never throw errors. "
                "If multiple objects can be extracted, return them all in the structured format."
            ),
            advanced=True,
        ),
        TableInput(
            name="output_schema",
            display_name="Output Schema",
            info=(
                "Schema Validation: Define the structure and data types for structured output. "
                "No validation if no output schema."
            ),
            advanced=True,
            required=False,
            value=[],
            table_schema=[
                {
                    "name": "name",
                    "display_name": "Name",
                    "type": "str",
                    "description": "Specify the name of the output field.",
                    "default": "field",
                    "edit_mode": EditMode.INLINE,
                },
                {
                    "name": "description",
                    "display_name": "Description",
                    "type": "str",
                    "description": "Describe the purpose of the output field.",
                    "default": "description of field",
                    "edit_mode": EditMode.POPOVER,
                },
                {
                    "name": "type",
                    "display_name": "Type",
                    "type": "str",
                    "edit_mode": EditMode.INLINE,
                    "description": "Indicate the data type of the output field (e.g., str, int, float, bool, dict).",
                    "options": ["str", "int", "float", "bool", "dict"],
                    "default": "str",
                },
                {
                    "name": "multiple",
                    "display_name": "As List",
                    "type": "boolean",
                    "description": "Set to True if this output field should be a list of the specified type.",
                    "default": "False",
                    "edit_mode": EditMode.INLINE,
                },
            ],
        ),
        *LCToolsAgentComponent.get_base_inputs(),
        BoolInput(
            name="add_current_date_tool",
            display_name="Current Date",
            advanced=True,
            info="If true, will add a tool to the agent that returns the current date.",
            value=False,
        ),
    ]

    outputs = [
        Output(name="response", display_name="Response", method="message_response"),
    ]

    # ──────────────────────────────────────────────────────────────────
    #  从数据库 Message → LangChain BaseMessage 的转换
    # ──────────────────────────────────────────────────────────────────

    def _build_lc_chat_history(self, messages: list) -> list:
        """把从数据库加载的 Message 列表转为 LangChain BaseMessage 列表。

        识别带有特殊 sender_name 的消息，还原为
        AIMessage(tool_calls=...) 和 ToolMessage(tool_call_id=...)，
        这样 LLM 就能在历史里看到完整的工具调用链。
        """
        lc_messages: list = []

        for msg in messages:
            sender_name = getattr(msg, "sender_name", "") or ""
            sender = getattr(msg, "sender", "") or ""
            text = getattr(msg, "text", "") or ""

            # ── 还原 AIMessage（带 tool_calls）──
            if sender_name == _TOOL_CALL_REQUEST:
                try:
                    data = json.loads(text)
                    content = data.get("content", "")
                    tool_calls = data.get("tool_calls", [])
                    for tc in tool_calls:
                        args = tc.get("args")
                        if isinstance(args, str):
                            try:
                                tc["args"] = json.loads(args)
                            except (json.JSONDecodeError, TypeError):
                                tc["args"] = {"input": args}
                    lc_messages.append(AIMessage(content=content, tool_calls=tool_calls))
                except (json.JSONDecodeError, KeyError, TypeError):
                    lc_messages.append(AIMessage(content=text))

            # ── 还原 ToolMessage ──
            elif sender_name == _TOOL_CALL_RESPONSE:
                try:
                    data = json.loads(text)
                    lc_messages.append(
                        ToolMessage(
                            content=data.get("content", ""),
                            tool_call_id=data.get("tool_call_id", ""),
                            name=data.get("tool_name", ""),
                        )
                    )
                except (json.JSONDecodeError, KeyError, TypeError):
                    pass

            # ── 普通用户消息 ──
            elif sender == "User":
                lc_messages.append(HumanMessage(content=text))

            # ── 普通 AI 消息 ──
            else:
                lc_messages.append(AIMessage(content=text))

        return lc_messages

    # ──────────────────────────────────────────────────────────────────
    #  把 intermediate_steps 写入数据库
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _group_intermediate_steps(intermediate_steps: list) -> list[list]:
        """把同一轮（同一个 AIMessage 发出的并行调用）的 step 分到一组。"""
        groups: list[list] = []
        current_group: list = []
        last_msg_id = None

        for step in intermediate_steps:
            if not isinstance(step, (tuple, list)) or len(step) < 2:
                continue
            action = step[0]
            ml = getattr(action, "message_log", None)
            msg_id = id(ml[-1]) if ml and len(ml) > 0 else id(action)

            if msg_id != last_msg_id:
                if current_group:
                    groups.append(current_group)
                current_group = [step]
                last_msg_id = msg_id
            else:
                current_group.append(step)

        if current_group:
            groups.append(current_group)
        return groups

    async def _store_tool_call_group(
        self, group: list, session_id: str | None, flow_id: str | None
    ) -> None:
        """存储一组工具调用：1 条 AIMessage（含所有 tool_calls）+ N 条 ToolMessage。"""
        first_action = group[0][0]

        # ── 提取原始 AIMessage 上的 tool_calls ──
        ai_content = ""
        tool_calls_data: list[dict] = []

        ml = getattr(first_action, "message_log", None)
        if ml and len(ml) > 0:
            original_ai = ml[-1]
            ai_content = getattr(original_ai, "content", "") or ""
            for tc in getattr(original_ai, "tool_calls", []):
                tool_calls_data.append(
                    {
                        "id": tc.get("id", ""),
                        "name": tc.get("name", ""),
                        "args": tc.get("args", {}),
                    }
                )

        # Fallback：从 action 对象构造
        if not tool_calls_data:
            for action, _ in group:
                ti = getattr(action, "tool_input", {})
                if isinstance(ti, str):
                    try:
                        ti = json.loads(ti)
                    except json.JSONDecodeError:
                        ti = {"input": ti}
                elif not isinstance(ti, dict):
                    ti = {"input": str(ti)}
                tool_calls_data.append(
                    {
                        "id": getattr(action, "tool_call_id", ""),
                        "name": getattr(action, "tool", "unknown"),
                        "args": ti,
                    }
                )

        # ── 存 AIMessage（带 tool_calls）──
        ai_payload = json.dumps(
            {"content": ai_content, "tool_calls": tool_calls_data}, default=str
        )
        ai_msg = Message(
            text=ai_payload, sender="Machine", sender_name=_TOOL_CALL_REQUEST
        )
        if session_id:
            ai_msg.session_id = session_id
        await astore_message(ai_msg, flow_id=flow_id)

        # ── 存每条 ToolMessage ──
        for action, observation in group:
            obs = (
                observation
                if isinstance(observation, str)
                else json.dumps(observation, default=str)
            )
            tool_payload = json.dumps(
                {
                    "content": obs,
                    "tool_call_id": getattr(action, "tool_call_id", ""),
                    "tool_name": getattr(action, "tool", "unknown"),
                },
                default=str,
            )
            tool_msg = Message(
                text=tool_payload, sender="Machine", sender_name=_TOOL_CALL_RESPONSE
            )
            if session_id:
                tool_msg.session_id = session_id
            await astore_message(tool_msg, flow_id=flow_id)

    async def _store_intermediate_steps(
        self,
        intermediate_steps: list,
        session_id: str | None,
        flow_id: str | None,
    ) -> None:
        """存储所有 intermediate_steps 到内存表。"""
        if not intermediate_steps:
            return
        groups = self._group_intermediate_steps(intermediate_steps)
        for group in groups:
            await self._store_tool_call_group(group, session_id, flow_id)

    # ──────────────────────────────────────────────────────────────────
    #  覆写 run_agent（核心修复）
    #  基类的 run_agent 把所有 Message 一律转成 HumanMessage/AIMessage，
    #  不包含 tool_calls / ToolMessage，所以 LLM 看不到工具调用历史。
    # ──────────────────────────────────────────────────────────────────

    async def run_agent(self, agent) -> Message:
        """运行 agent，正确还原历史里的 tool 消息，并在执行后保存新的 tool 调用。"""
        persist = getattr(self, "persist_tool_history", True)

        # ── 构建输入文本 ──
        if isinstance(self.input_value, Message):
            input_text = self.input_value.text
        elif isinstance(self.input_value, str):
            input_text = self.input_value
        else:
            input_text = str(self.input_value)

        # ── 把 chat_history 转换为正确的 LangChain 消息列表 ──
        chat_history_lc = self._build_lc_chat_history(self.chat_history or [])

        # ── 创建 AgentExecutor ──
        agent_executor = AgentExecutor(
            agent=agent,
            tools=self.tools or [],
            verbose=getattr(self, "verbose", True),
            handle_parsing_errors=getattr(self, "handle_parsing_errors", True),
            max_iterations=getattr(self, "max_iterations", 15),
            return_intermediate_steps=persist,
        )

        input_dict = {
            "input": input_text,
            "chat_history": chat_history_lc,
            "system_prompt": getattr(self, "system_prompt", ""),
        }

        # ── 执行 ──
        result = await agent_executor.ainvoke(
            input_dict,
            config={"callbacks": self.get_langchain_callbacks()},
        )

        # ── 获取 session / flow 信息 ──
        session_id = (
            getattr(self.graph, "session_id", None) if hasattr(self, "graph") else None
        )
        flow_id = (
            getattr(self.graph, "flow_id", None) if hasattr(self, "graph") else None
        )

        # ── 存工具调用记录（在最终回复之前写入，保证时间戳顺序正确）──
        if persist and "intermediate_steps" in result:
            try:
                await self._store_intermediate_steps(
                    result["intermediate_steps"], session_id, flow_id
                )
                await logger.adebug(
                    f"Persisted {len(result['intermediate_steps'])} tool call step(s) to chat history."
                )
            except Exception as e:
                await logger.aerror(f"Failed to persist tool call history: {e}")

        # ── 提取最终输出 ──
        output = result.get("output", "")
        if not output:
            output = str(result)

        # ── 构建返回 Message ──
        message = Message(
            text=str(output),
            sender="Machine",
            sender_name=getattr(self, "model_name", self.display_name),
        )
        if session_id:
            message.session_id = session_id

        self.status = message
        return message

    # ──────────────────────────────────────────────────────────────────
    #  原有方法
    # ──────────────────────────────────────────────────────────────────

    async def get_agent_requirements(self):
        """Get the agent requirements for the agent."""
        llm_model, display_name = await self.get_llm()
        self.model_name = display_name

        self.chat_history = await self.get_memory_data()
        await logger.adebug(f"Retrieved {len(self.chat_history)} chat history messages")
        if isinstance(self.chat_history, Message):
            self.chat_history = [self.chat_history]

        if self.add_current_date_tool:
            if not isinstance(self.tools, list):
                self.tools = []
            current_date_tool = (
                (await CurrentDateComponent(**self.get_base_args()).to_toolkit()).pop(0)
            )
            if not isinstance(current_date_tool, StructuredTool):
                msg = "CurrentDateComponent must be converted to a StructuredTool"
                raise TypeError(msg)
            self.tools.append(current_date_tool)

        self.set_tools_callbacks(self.tools, self._get_shared_callbacks())
        return llm_model, self.chat_history, self.tools

    async def message_response(self) -> Message:
        try:
            llm_model, self.chat_history, self.tools = (
                await self.get_agent_requirements()
            )
            self.set(
                llm=llm_model,
                tools=self.tools or [],
                chat_history=self.chat_history,
                input_value=self.input_value,
                system_prompt=self.system_prompt,
            )
            agent = self.create_agent_runnable()
            result = await self.run_agent(agent)
            self._agent_result = result

        except (ValueError, TypeError, KeyError) as e:
            await logger.aerror(f"{type(e).__name__}: {e!s}")
            raise
        except ExceptionWithMessageError as e:
            await logger.aerror(f"ExceptionWithMessageError occurred: {e}")
            raise
        except Exception as e:
            await logger.aerror(f"Unexpected error: {e!s}")
            raise
        else:
            return result

    def _preprocess_schema(self, schema):
        """Preprocess schema to ensure correct data types for build_model_from_schema."""
        processed_schema = []
        for field in schema:
            processed_field = {
                "name": str(field.get("name", "field")),
                "type": str(field.get("type", "str")),
                "description": str(field.get("description", "")),
                "multiple": field.get("multiple", False),
            }
            if isinstance(processed_field["multiple"], str):
                processed_field["multiple"] = processed_field["multiple"].lower() in [
                    "true",
                    "1",
                    "t",
                    "y",
                    "yes",
                ]
            processed_schema.append(processed_field)
        return processed_schema

    async def build_structured_output_base(self, content: str):
        """Build structured output with optional BaseModel validation."""
        json_pattern = r"\{.*\}"
        schema_error_msg = "Try setting an output schema"

        json_data = None
        try:
            json_data = json.loads(content)
        except json.JSONDecodeError:
            json_match = re.search(json_pattern, content, re.DOTALL)
            if json_match:
                try:
                    json_data = json.loads(json_match.group())
                except json.JSONDecodeError:
                    return {"content": content, "error": schema_error_msg}
            else:
                return {"content": content, "error": schema_error_msg}

        if (
            not hasattr(self, "output_schema")
            or not self.output_schema
            or len(self.output_schema) == 0
        ):
            return json_data

        try:
            processed_schema = self._preprocess_schema(self.output_schema)
            output_model = build_model_from_schema(processed_schema)

            if isinstance(json_data, list):
                validated_objects = []
                for item in json_data:
                    try:
                        validated_obj = output_model.model_validate(item)
                        validated_objects.append(validated_obj.model_dump())
                    except ValidationError as e:
                        await logger.aerror(f"Validation error for item: {e}")
                        validated_objects.append(
                            {"data": item, "validation_error": str(e)}
                        )
                return validated_objects

            try:
                validated_obj = output_model.model_validate(json_data)
                return [validated_obj.model_dump()]
            except ValidationError as e:
                await logger.aerror(f"Validation error: {e}")
                return [{"data": json_data, "validation_error": str(e)}]

        except (TypeError, ValueError) as e:
            await logger.aerror(f"Error building structured output: {e}")
            return json_data

    async def json_response(self) -> Data:
        """Convert agent response to structured JSON Data output with schema validation."""
        try:
            system_components = []

            agent_instructions = getattr(self, "system_prompt", "") or ""
            if agent_instructions:
                system_components.append(f"{agent_instructions}")

            format_instructions = getattr(self, "format_instructions", "") or ""
            if format_instructions:
                system_components.append(f"Format instructions: {format_instructions}")

            if (
                hasattr(self, "output_schema")
                and self.output_schema
                and len(self.output_schema) > 0
            ):
                try:
                    processed_schema = self._preprocess_schema(self.output_schema)
                    output_model = build_model_from_schema(processed_schema)
                    schema_dict = output_model.model_json_schema()
                    schema_info = (
                        "You are given some text that may include format instructions, "
                        "explanations, or other content alongside a JSON schema.\n\n"
                        "Your task:\n"
                        "- Extract only the JSON schema.\n"
                        "- Return it as valid JSON.\n"
                        "- Do not include format instructions, explanations, or extra text.\n\n"
                        "Input:\n"
                        f"{json.dumps(schema_dict, indent=2)}\n\n"
                        "Output (only JSON schema):"
                    )
                    system_components.append(schema_info)
                except (ValidationError, ValueError, TypeError, KeyError) as e:
                    await logger.aerror(
                        f"Could not build schema for prompt: {e}", exc_info=True
                    )

            combined_instructions = (
                "\n\n".join(system_components) if system_components else ""
            )
            llm_model, self.chat_history, self.tools = (
                await self.get_agent_requirements()
            )
            self.set(
                llm=llm_model,
                tools=self.tools or [],
                chat_history=self.chat_history,
                input_value=self.input_value,
                system_prompt=combined_instructions,
            )

            try:
                structured_agent = self.create_agent_runnable()
            except (NotImplementedError, ValueError, TypeError) as e:
                await logger.aerror(f"Error with structured chat agent: {e}")
                raise
            try:
                result = await self.run_agent(structured_agent)
            except (
                ExceptionWithMessageError,
                ValueError,
                TypeError,
                RuntimeError,
            ) as e:
                await logger.aerror(f"Error with structured agent result: {e}")
                raise

            if hasattr(result, "content"):
                content = result.content
            elif hasattr(result, "text"):
                content = result.text
            else:
                content = str(result)

        except (
            ExceptionWithMessageError,
            ValueError,
            TypeError,
            NotImplementedError,
            AttributeError,
        ) as e:
            await logger.aerror(f"Error with structured chat agent: {e}")
            content_str = "No content returned from agent"
            return Data(data={"content": content_str, "error": str(e)})

        try:
            structured_output = await self.build_structured_output_base(content)

            if isinstance(structured_output, list) and structured_output:
                if len(structured_output) == 1:
                    return Data(data=structured_output[0])
                return Data(data={"results": structured_output})
            if isinstance(structured_output, dict):
                return Data(data=structured_output)
            return Data(data={"content": content})

        except (ValueError, TypeError) as e:
            await logger.aerror(f"Error in structured output processing: {e}")
            return Data(data={"content": content, "error": str(e)})

    async def get_memory_data(self):
        messages = (
            await MemoryComponent(**self.get_base_args())
            .set(
                session_id=self.graph.session_id,
                context_id=self.context_id,
                order="Ascending",
                n_messages=self.n_messages,
            )
            .retrieve_messages()
        )
        return [
            message
            for message in messages
            if getattr(message, "id", None) != getattr(self.input_value, "id", None)
        ]

    async def get_llm(self):
        """Construct the generic OpenAI-compatible LLM."""
        if not self.base_url:
            raise ValueError("Base URL is required to initialize the agent.")
        if not self.model_name:
            raise ValueError("Model Name is required to initialize the agent.")

        try:
            llm = ChatOpenAI(
                model=self.model_name,
                base_url=self.base_url,
                api_key=self.api_key or "not-needed",
                temperature=self.temperature,
            )
            return llm, self.model_name
        except Exception as e:
            await logger.aerror(f"Error building language model: {e!s}")
            raise ValueError(f"Failed to initialize language model: {e!s}") from e

    def delete_fields(
        self, build_config: dotdict, fields: dict | list[str]
    ) -> None:
        """Delete specified fields from build_config."""
        for field in fields:
            if build_config is not None and field in build_config:
                build_config.pop(field, None)

    async def update_build_config(
        self,
        build_config: dotdict,
        field_value: str,
        field_name: str | None = None,
    ) -> dotdict:
        for key, value in build_config.items():
            if isinstance(value, dict):
                if value.get("input_types") is None:
                    build_config[key]["input_types"] = []
            elif hasattr(value, "input_types") and value.input_types is None:
                value.input_types = []

        return dotdict(
            {
                k: v.to_dict() if hasattr(v, "to_dict") else v
                for k, v in build_config.items()
            }
        )

    async def _get_tools(self) -> list[Tool]:
        component_toolkit = get_component_toolkit()
        tools_names = self._build_tools_names()
        agent_description = self.get_tool_description()
        description = f"{agent_description}{tools_names}"

        tools = component_toolkit(component=self).get_tools(
            tool_name="Call_Agent",
            tool_description=description,
            callbacks=self.get_langchain_callbacks(),
        )
        if hasattr(self, "tools_metadata"):
            tools = component_toolkit(
                component=self, metadata=self.tools_metadata
            ).update_tools_metadata(tools=tools)

        return tools