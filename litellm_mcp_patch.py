import json
import traceback
import re
import ast
import copy
from typing import Optional, Union
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy.proxy_server import UserAPIKeyAuth, DualCache

L = 100
SEP_EQ = "=" * L
SEP_DA = "-" * (L // 2)

class SimpleInterceptor(CustomLogger):

    async def async_pre_call_hook(self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: str) -> Optional[dict]:
        try:
            messages = data.get("messages", [])
            if messages and isinstance(messages, list):

                new_messages = []
                pattern = re.compile(
                    r"TextContent\(type='text',\s*text=(?P<t_q>['\"])(?P<text>.*?)(?P=t_q)(?=\s*,\s*annotations=)|"
                    r"ImageContent\(type='image',\s*data=(?P<i_q>['\"])(?P<data>.*?)(?P=i_q),\s*mimeType=(?P<m_q>['\"])(?P<mime>.*?)(?P=m_q)(?=\s*,\s*annotations=)",
                    re.DOTALL
                )

                for msg in messages:
                    # 仅当它是 tool 且包含 Langflow 的图像标记时处理
                    if msg.get("role") == "tool" and isinstance(msg.get("content"), str) and "ImageContent(type='image'" in msg.get("content"):
                        
                        extracted_parts = []
                        match_found = False

                        for match in pattern.finditer(msg["content"]):
                            match_found = True
                            if match.group('text') is not None:
                                raw_text = match.group('text')
                                quote = match.group('t_q')
                                try:
                                    parsed_text = ast.literal_eval(f"{quote}{raw_text}{quote}")
                                except Exception:
                                    parsed_text = raw_text.replace('\\n', '\n')
                                extracted_parts.append({"type": "text", "text": parsed_text})

                            elif match.group('data') is not None:
                                base64_data = match.group('data')
                                mime_type = match.group('mime')
                                extracted_parts.append({"type": "image_url","image_url": {"url": f"data:{mime_type};base64,{base64_data}"}})

                        if match_found and extracted_parts:
                            # 1. 保留原本的 tool 消息，将其内容设为占位符提示
                            new_messages.append({
                                "role": "tool",
                                "tool_call_id": msg.get("tool_call_id"),
                                "content": "Tool executed successfully. Visual and text results are provided in the immediately following user message."
                            })
                            # 2. 紧接一条 user 消息，专门用来发送图片和文本，保证时间线不乱
                            new_messages.append({"role": "user","content": extracted_parts})
                            continue  # 跳过原有的 tool 消息追加

                    # 普通消息直接保留
                    new_messages.append(msg)

                data["messages"] = new_messages

            # ==========================================
            # 日志打印部分：深拷贝并截断 Base64 以供展示
            # ==========================================
            log_messages = copy.deepcopy(data.get("messages", []))
            for m in log_messages:
                if isinstance(m.get("content"), list):
                    for part in m["content"]:
                        if part.get("type") == "image_url":
                            url = part.get("image_url", {}).get("url", "")
                            if url.startswith("data:image"):
                                idx = url.find("base64,")
                                if idx != -1:
                                    prefix = url[:idx + 7]
                                    b64 = url[idx + 7:]
                                    # 保留前四个和后四个字符
                                    if len(b64) > 8:
                                        trunc_b64 = f"{b64[:4]}...(base64 truncated)...{b64[-4:]}"
                                        part["image_url"]["url"] = prefix + trunc_b64

            print(f"\n\n{SEP_EQ}\n****** API Request ******\n{SEP_EQ}")
            print(f"Target Model: {data.get('model')}\n")
            if log_messages:
                print(f"{SEP_DA}\n------ Payload ------\n{SEP_DA}\n")
                print(json.dumps(log_messages, indent=2, ensure_ascii=False))
            print(f"\n{SEP_EQ}\n")

        except Exception as e:
            print(f"Error in pre_call_hook: {e}")
            traceback.print_exc()
        return data

    async def log_stream_event(self, kwargs, response_obj, start_time, end_time):
        chunks = []
        async def stream_wrapper():
            async for chunk in response_obj:
                chunks.append(chunk)
                yield chunk
            kwargs["complete_streaming_response"] = self.stream_chunk_builder(chunks=chunks, kwargs=kwargs)
        return stream_wrapper()

    async def async_log_success_event(self, kwargs: dict, response_obj, start_time, end_time):
        try:
            resp = kwargs.get("complete_streaming_response", response_obj).model_dump()
            choices = resp.get("choices", [])
            msg = choices[0].get("message") if choices and isinstance(choices, list) else None

            print(f"\n\n{SEP_EQ}\n****** API Response (Success) ******\n{SEP_EQ}\n")
            if msg:
                print(json.dumps(msg, indent=2, ensure_ascii=False))
            print(f"\n{SEP_EQ}\n")
        except Exception:
            pass

    async def async_log_failure_event(self, kwargs: dict, start_time, end_time, **extra):
        try:
            print(f"\n\n{SEP_EQ}\n!!!!!! API Request (Failed) !!!!!!\n{SEP_EQ}\n")
            print(f"Error: {kwargs.get('exception')}")
            print(f"\n{SEP_EQ}\n")
        except Exception:
            pass

interceptor_instance = SimpleInterceptor()