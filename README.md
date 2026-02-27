# Langflow MCP Vision Fix Proxy
Fixes Langflow (≤1.7.3) sending MCP images as text. A local LiteLLM proxy intercepts requests, extracts Base64 data via regex, and restructures the payload for Vision models.


## Quick Start:
1.  **Config:** Update `config.yaml` with your real Model and API Key.
2.  **Launch:**
    *   **Windows:** Run `run-langflow-1.7.3.bat` and `run-litellm.bat`.
    *   **Linux:** Run `run-langflow-1.7.3.sh` and `run-litellm.sh` (⚠️ **Note: Linux scripts are currently untested**).
    *   Langflow starts @ http://localhost:7860, Proxy starts @ http://localhost:4000.
3.  **Add Custom Agent:** In Langflow UI, drag a **Custom Component** to your flow, click "Code" (`</>`), and replace it with the contents of `mcp_vision_agent.py`.
4.  **Connect:** On this new custom Agent node, set **Base URL** to `http://localhost:4000/v1`, use any API Key, and select a model defined in your config.


## Testing the Fix
Test vision capabilities using [mcp-file-reader](https://github.com/YifeiDevs/mcp-file-reader):

1. Add the server to Langflow MCP.
2. Ask your Agent to describe a local or remote image.
* **Without proxy:** Model fails on raw `ImageContent(...)` text.
* **With proxy:** Payload is dynamically rebuilt, and the model sees the image.