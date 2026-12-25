# HaImageGenerator

A local Streamable HTTP MCP server for ComfyUI and Open WebUI. It returns generated PNGs as MCP image content and keeps image IDs and canonical character references in SQLite. The built-in Ollama proxy coordinates conversational inference and image generation on one GPU.

## Configuration

On first run, HaImageGenerator creates an empty `config.json` in the OS config directory.

| OS | Default file |
|---|---|
| Windows | `%APPDATA%\HaImage\config.json` |
| Linux | `$XDG_CONFIG_HOME/HaImage/config.json`, or `~/.config/HaImage/config.json` |
| macOS | `~/Library/Application Support/HaImage/config.json` |

You can leave both the workflow and LoRA registries empty. With no workflows, the server omits image generation, editing, and their job controls. Manual `free_memory`, the Ollama proxy, image import, and character tools that use existing reference images remain available. LoRAs are optional for image generation.

Use `--config <path>` to run with an existing config file. Relative workflow and storage paths resolve from the configuration file's directory.

## Windows setup

Use the Windows release binary. Start your installed Ollama and ComfyUI Desktop, then verify their API addresses from PowerShell.

```powershell
Invoke-RestMethod http://127.0.0.1:11434/api/version
Invoke-RestMethod http://127.0.0.1:8188/system_stats
Invoke-RestMethod http://127.0.0.1:8080/api/version
nvidia-smi
```

1. To enable generation, create `%APPDATA%\HaImage\workflows-local`. In ComfyUI, open your working MOSS-Image workflow, enable the API export option if necessary, and save it **in API format** as `moss-standard.json` in that directory. Keep your working model, encoder, VAE, sampler, and scheduler settings in the graph. The API export has node IDs as its top-level keys and a `class_type` and `inputs` for each node.
2. Use `examples/moss.config.json` as the starting point for `%APPDATA%\HaImage\config.json`. Replace the example node IDs and keys with the ones in the export. The `model` slot points at a downstream input connected to the model, such as the sampler's `model` input.
3. Set `minimum_free_mib` to the minimum your workflow needs before submission. The example uses 6144 MiB as a starting value. Keep `verify_gpu` enabled for VRAM checks. HaImageGenerator uses ComfyUI’s primary device by default. Set `gpu_index` only to override it with a specific NVIDIA device index. That override requires `nvidia-smi` on PATH.
4. Download the Windows archive from [GitHub Releases](https://github.com/hadeutscher/HaImageGenerator/releases), extract `haimage.exe` into this directory, and start it from PowerShell.

```powershell
.\haimage.exe
```

The default bind address is loopback and the default port is 8765. `GET /health` reports the process and workflow count. The MCP tool `get_gpu_status` queries the upstream services and the selected device’s memory. Use a single HaImageGenerator process with its own storage directory. For optional Task Scheduler startup, run PowerShell under the Windows account that owns the checkout and configure the action to run the full path to `Start-HaImage.ps1`. Keep Ollama and ComfyUI available on their configured ports.

## Connect Open WebUI

1. In Open WebUI's admin connection settings, configure the Ollama URL as `http://127.0.0.1:8765` and disable the corresponding direct connection to port 11434. The proxy relays Ollama model discovery and inference, including streaming.
2. In the admin tools settings, add an **MCP (Streamable HTTP)** server with URL `http://127.0.0.1:8765/mcp`. Select bearer authentication if you set `HAIMAGE_TOKEN` on the server. Enable the tool server for the conversation and use a model that supports tool calling. Select **Native** function calling for that model. [Open WebUI MCP documentation](https://docs.openwebui.com/features/plugin/tools/mcp/)
3. Ask the model to illustrate a scene with a standalone visual prompt. With the default synchronous call, each result includes image metadata and PNG blocks. Once you have confirmed inline display, switch off any duplicate native image generation integration.

For Open WebUI in Docker, use the host address reachable **from the Open WebUI backend**, commonly `host.docker.internal` on Docker Desktop. Use `-BindAddress` and set `-AllowHost` to the exact Host header including port, for example `host.docker.internal:8765`. Non-loopback binding requires a random `HAIMAGE_TOKEN` of at least 32 characters. Configure that bearer token for **both** connections. Limit traffic to the local host or container network and use a TLS reverse proxy if the connection crosses a network where the token could be observed. The token grants access to every tool and stored image.

## Register workflows, adapters, and characters

- **Workflows** are trusted API exports listed in the local config. A slot is a node ID and the exact key under its `inputs`. Map the prompt, seed, output nodes, and any editable dimensions. Use `defaults` to apply sampler settings as pairs of slot and value. Preserve model filenames and the rest of the graph in the export. Startup detects missing mappings and configured adapter incompatibilities. ComfyUI validates its node types and installed model files on submission.
- **Adapters** have a model family, filename, default strengths and optional trigger words. Set the workflow's `model` slot for model-only loading. Also set its `clip` slot if you need CLIP strength. The server chains standard ComfyUI nodes at these connections. Workflow defaults and character preferences can be overridden by the caller's adapter settings.
- **Editing** needs a working API export with image conditioning. Register it with `"capability": "edit"`, map its image loader inputs in `references`, and set `default_edit` to its registry ID. For a standard `LoadImage` node, map the `image` key. The server uploads reference PNGs in order and fills extra fixed slots with the first reference. The graph's slot count limits how many distinct references can be used. Confirm an edit graph directly in ComfyUI before registering it. A native MOSS editing graph and compatibility with the existing INT8 ConvRot checkpoint and editing LoRA still need validation on the Windows host.
- **Characters** store appearance text, canonical image IDs, optional adapter preferences, and metadata. Use `create_character` with stored image IDs or omit them to generate a portrait. Include character IDs in future requests to select the default edit workflow and add canonical references and appearance text. For an existing file, import it locally and use its returned ID.

```powershell
.\haimage.exe --import-image "C:\Pictures\reference.png"
```

The SQLite file and images live in `storage` and its `images` directory by default. You can configure a separate `output_directory`. Back up both locations together. ComfyUI also retains its own generated output files and uploaded copies under `input/haimage`. Image metadata omits the source prompt.

## GPU scheduling and failure recovery

Automatic model unloading defaults to enabled. To keep both services' models loaded according to their own policies, set `"unload_models": false` in your config file and restart the server. This skips the Ollama unload and ComfyUI cache release requests. GPU scheduling and ComfyUI queue draining still apply. With `verify_gpu` enabled, generation still requires `minimum_free_mib` free VRAM before submission.

The `free_memory` MCP tool cancels HaImageGenerator jobs, clears the entire ComfyUI queue, and interrupts active ComfyUI work, including jobs submitted by other clients. It then requests model unloading and cache release. It takes no arguments, works with either value of `unload_models`, and returns `requested` once ComfyUI accepts those requests. ComfyUI performs the release asynchronously.

The proxy holds the same GPU lock as MCP generation for the full Ollama inference response. For normal tool calls the Ollama stream ends before Open WebUI executes the tool. When the tool returns, the next Ollama request can load the model on demand. Ollama's scheduler defers expiry while a runner has active references. The server verifies that `/api/ps` is empty and polls free memory on ComfyUI’s primary device before submitting prompts. It keeps ComfyUI loaded across an entire batch. After the queue drains it requests `/free` and waits for free memory to return near the measured baseline. That is a VRAM check. ComfyUI's `/free` endpoint queues the unload and offers no loaded-model inventory in this API. [Ollama scheduler](https://github.com/ollama/ollama/blob/main/server/sched.go) · [ComfyUI API](https://github.com/Comfy-Org/ComfyUI/blob/master/server.py)

Keep GPU inference clients on the proxy and schedule ComfyUI submissions through this process for exclusive access. A direct Ollama request or manual ComfyUI submission bypasses coordination. If ComfyUI is already busy when generation begins, the request fails with a queue error. If cleanup is blocked, the server preserves a recovery marker and retries recovery before accepting the next GPU operation, including after a process restart.

Use `wait=false` to get a generation ID, then call `get_generation_status` or `cancel_generation`. Completed images are available through `get_image` or via `include_images=true` on status. Recent job status is in memory. Saved images and characters persist. New ComfyUI versions expose per-job cancellation. On older versions the server deletes only its own pending prompt and lets a running prompt drain. Read retries, inference timeout, generation timeout, recovery timeout, poll interval, and VRAM thresholds are configurable.

## Development and verification

```sh
cargo test --locked
cargo run --locked -- --config examples/cloud.config.json
```

The cloud example starts the HTTP server for health and tool discovery with an empty registry. The tests start simulated Ollama and ComfyUI HTTP servers and call the real MCP transport, covering image output, character persistence and editing, batch unload, streaming coordination, scoped cancellation, and recovery. Tests do not need GPU drivers or model downloads.

Source review confirmed Streamable HTTP and binary image handling in Open WebUI's development source declaring version 0.14.3. The MCP server uses rmcp with Streamable HTTP. ComfyUI development source declaring 0.49.0 includes prompt submission, job-specific cancellation, queued memory release, image upload and retrieval. OpenMOSS documents native text-to-image and the native loader settings. Windows desktop versions and real rendering need a local smoke test. [Open WebUI MCP client](https://github.com/open-webui/open-webui/blob/main/backend/open_webui/utils/mcp/client.py) · [Open WebUI image handling](https://github.com/open-webui/open-webui/blob/main/backend/open_webui/utils/middleware.py) · [OpenMOSS native ComfyUI guide](https://github.com/OpenMOSS/MOSS-Image/tree/main/comfyui)

For that smoke test, start with a single 768 × 768 generation using `moss-standard`. Check the Ollama unload, successful ComfyUI output, VRAM recovery, image display, and the next conversational response. Repeat with a separately validated edit graph and canonical character images. Use two different random seeds to assess character consistency visually.

## Release binaries

GitHub Actions uses cargo-dist to publish Windows x64 ZIP and Linux x64 tar.xz archives with checksums. After the release commit is on `master`, create and push a Git tag matching the version in `Cargo.toml` (for example `v0.1.0`). Check the Release workflow and download the archive for your platform from the corresponding GitHub Release.

To build locally, run `cargo build --locked --release`. The executable is under `target/release`. To update the generated workflow after changing `dist-workspace.toml`, use cargo-dist 0.31.0 and run `dist generate`. Validate the release plan with `dist plan`.
