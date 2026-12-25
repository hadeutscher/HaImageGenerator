use super::*;
use crate::storage::Table;
use axum::http::Method;
use base64::{Engine, engine::general_purpose::STANDARD};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    io::Cursor,
    sync::Mutex,
    time::Duration,
};
use tempfile::TempDir;
use tokio::{
    sync::Notify,
    task::JoinHandle,
    time::{sleep, timeout},
};

struct Mock {
    state: Mutex<MockState>,
    chat_end: Arc<Notify>,
    png: Vec<u8>,
}

struct MockState {
    loaded: bool,
    hold: bool,
    reject_free: bool,
    graphs: BTreeMap<String, serde_json::Value>,
    running: HashSet<String>,
    pending: HashSet<String>,
    cancelled: HashSet<String>,
    events: Vec<String>,
}

async fn upstream(State(mock): State<Arc<Mock>>, request: Request) -> Response {
    let path = request.uri().path().to_owned();
    let method = request.method().clone();
    let body = to_bytes(request.into_body(), MAX_PROXY_BODY).await.unwrap();
    let json_body = || serde_json::from_slice::<serde_json::Value>(&body).unwrap();
    let mut state = mock.state.lock().unwrap();
    match (method, path.as_str()) {
        (Method::POST, "/api/chat") => {
            state.events.push("chat-start".into());
            state.loaded = true;
            let chat = mock.clone();
            let first =
                futures_util::stream::once(async { Ok::<_, std::io::Error>(r#"{"done":false}"#) });
            let last = futures_util::stream::once(async move {
                chat.chat_end.notified().await;
                chat.state.lock().unwrap().events.push("chat-end".into());
                Ok(r#"{"done":true}"#)
            });
            (
                [(header::CONTENT_TYPE, "application/x-ndjson")],
                Body::from_stream(first.chain(last)),
            )
                .into_response()
        }
        (Method::GET, "/api/ps") => Json(if state.loaded {
            json!({"models": [{"name": "chat"}]})
        } else {
            json!({"models": []})
        })
        .into_response(),
        (Method::POST, "/api/generate") => {
            assert_eq!(json_body()["keep_alive"], 0);
            state.events.push("ollama-unload".into());
            state.loaded = false;
            Json(json!({"done": true})).into_response()
        }
        (Method::GET, "/system_stats") => {
            const MIB: u64 = 1024 * 1024;
            Json(json!({"devices": [
                {"name": "cuda:1 Test 12 GiB GPU", "type": "cuda", "index": 1,
                 "vram_total": 12288 * MIB, "vram_free": 7500 * MIB, "torch_vram_free": 1000 * MIB},
                {"name": "cuda:0 Test 6 GiB GPU", "type": "cuda", "index": 0,
                 "vram_total": 6144 * MIB, "vram_free": 6029 * MIB, "torch_vram_free": 0},
            ]}))
            .into_response()
        }
        (Method::GET, "/queue") => {
            let running: Vec<_> = state.running.iter().map(|id| json!([0, id])).collect();
            let pending: Vec<_> = state.pending.iter().map(|id| json!([0, id])).collect();
            Json(json!({"queue_running": running, "queue_pending": pending})).into_response()
        }
        (Method::POST, "/queue") => {
            assert_eq!(json_body(), json!({"clear": true}));
            state.pending.clear();
            state.events.push("comfy-clear".into());
            StatusCode::OK.into_response()
        }
        (Method::POST, "/interrupt") => {
            assert_eq!(json_body(), json!({}));
            let running = std::mem::take(&mut state.running);
            state.cancelled.extend(running);
            state.events.push("comfy-interrupt".into());
            StatusCode::OK.into_response()
        }
        (Method::POST, "/prompt") => {
            let id = (state.graphs.len() + 1).to_string();
            state.events.push(format!("prompt-{id}"));
            state
                .graphs
                .insert(id.clone(), json_body()["prompt"].clone());
            if state.hold {
                state.running.insert(id.clone());
            }
            Json(json!({"prompt_id": id})).into_response()
        }
        (Method::POST, "/free") => {
            assert!(state.running.is_empty());
            assert_eq!(
                json_body(),
                json!({"unload_models": true, "free_memory": true})
            );
            state.events.push("comfy-free".into());
            if state.reject_free {
                StatusCode::SERVICE_UNAVAILABLE
            } else {
                StatusCode::OK
            }
            .into_response()
        }
        (Method::POST, "/upload/image") => {
            assert!(body.windows(4).any(|window| window == b"\x89PNG"));
            state.events.push("upload".into());
            Json(json!({"name": "reference.png", "subfolder": "haimage"})).into_response()
        }
        (Method::GET, "/view") => mock.png.clone().into_response(),
        (Method::GET, path) if path.starts_with("/history/") => {
            let id = &path[9..];
            if state.running.contains(id) || !state.graphs.contains_key(id) {
                return Json(json!({})).into_response();
            }
            let status = if state.cancelled.contains(id) {
                "error"
            } else {
                "success"
            };
            Json(json!({id: {"status": {"status_str": status}, "outputs": {
                "out": {"images": [{"type": "output", "filename": "test.png"}]}
            }}}))
            .into_response()
        }
        (Method::POST, path) if path.starts_with("/api/jobs/") && path.ends_with("/cancel") => {
            let id = &path[10..path.len() - "/cancel".len()];
            state.running.remove(id);
            state.cancelled.insert(id.into());
            state.events.push(format!("cancel-{id}"));
            Json(json!({"cancelled": true})).into_response()
        }
        _ => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn serve(router: Router) -> (String, JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    (
        url,
        tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        }),
    )
}

struct Stack {
    _root: TempDir,
    _tasks: [JoinHandle<()>; 2],
    url: String,
    http: reqwest::Client,
    mock: Arc<Mock>,
    jobs: Arc<JobManager>,
}

impl Drop for Stack {
    fn drop(&mut self) {
        for task in &self._tasks {
            task.abort();
        }
    }
}

impl Stack {
    async fn new(unload_models: bool) -> Self {
        Self::with_config(unload_models, |_| {}).await
    }

    async fn with_config(
        unload_models: bool,
        configure: impl FnOnce(&mut serde_json::Value),
    ) -> Self {
        let root = tempfile::tempdir().unwrap();
        let mut png = Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(8, 8)
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
        let mock = Arc::new(Mock {
            state: Mutex::new(MockState {
                loaded: true,
                hold: false,
                reject_free: false,
                graphs: BTreeMap::new(),
                running: HashSet::new(),
                pending: HashSet::new(),
                cancelled: HashSet::new(),
                events: vec![],
            }),
            chat_end: Arc::new(Notify::new()),
            png: png.into_inner(),
        });
        let (upstream_url, fixture) =
            serve(Router::new().fallback(upstream).with_state(mock.clone())).await;
        let base = root.path();
        fs::write(base.join("graph.json"), json!({
            "load": {"class_type": "UNETLoader", "inputs": {"unet_name": "fake.safetensors"}},
            "sample": {"class_type": "FakeSampler", "inputs": {"model": ["load", 0], "seed": 1}},
            "prompt": {"class_type": "FakePrompt", "inputs": {"text": ""}},
            "ref": {"class_type": "LoadImage", "inputs": {"image": ""}},
            "out": {"class_type": "SaveImage", "inputs": {}},
        }).to_string()).unwrap();
        let mut template = json!({"path": "graph.json", "model_family": "moss-image", "capability": "generate",
            "prompt": {"node": "prompt", "key": "text"}, "model": {"node": "sample", "key": "model"},
            "seed": {"node": "sample", "key": "seed"}, "output_nodes": ["out"]});
        let generate = template.clone();
        template["capability"] = json!("edit");
        template["references"] = json!([{"node": "ref", "key": "image"}]);
        let path = base.join("config.json");
        let mut config = json!({"ollama_url": upstream_url, "comfy_url": upstream_url, "verify_gpu": false,
            "unload_models": unload_models, "poll_interval": 0.02, "recovery_timeout": 1, "generation_timeout": 3,
            "default_generate": "test", "default_edit": "edit", "workflows": {"test": generate, "edit": template},
            "loras": {"style": {"filename": "example-style.safetensors", "model_family": "moss-image",
                "default_strength": 0.8, "trigger_words": ["example_style"]}}
        });
        configure(&mut config);
        fs::write(&path, config.to_string()).unwrap();
        let settings = Arc::new(Settings::read(&path).unwrap());
        let templates = settings.load_workflows(base).unwrap();
        let storage = Storage::new(&settings).unwrap();
        let services = Arc::new(Services::new(settings).unwrap());
        let shutdown = CancellationToken::new();
        let jobs = Arc::new(JobManager::new(
            services,
            storage,
            templates,
            shutdown.clone(),
        ));
        let (url, server) = serve(app(
            jobs.clone(),
            Access::new("test-token", &[]).unwrap(),
            shutdown,
        ))
        .await;
        let http = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(6))
            .build()
            .unwrap();
        let stack = Self {
            _root: root,
            _tasks: [fixture, server],
            url,
            http,
            mock,
            jobs,
        };
        let initialized = stack
            .rpc(
                "initialize",
                json!({"protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"}}),
            )
            .await;
        assert_eq!(initialized["protocolVersion"], "2025-06-18");
        stack
    }

    async fn rpc(&self, method: &str, params: serde_json::Value) -> serde_json::Value {
        let response = self
            .http
            .post(format!("{}/mcp", self.url))
            .bearer_auth("test-token")
            .header(header::ACCEPT, "application/json, text/event-stream")
            .header("MCP-Protocol-Version", "2025-06-18")
            .json(&json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}))
            .send()
            .await
            .unwrap();
        let status = response.status();
        let body = response.text().await.unwrap();
        assert!(status.is_success(), "{status} {body}");
        let message = body
            .lines()
            .find_map(|line| line.strip_prefix("data: "))
            .unwrap_or(&body);
        let value: serde_json::Value = serde_json::from_str(message).unwrap();
        assert!(value.get("error").is_none(), "{value}");
        value["result"].clone()
    }

    async fn tool(&self, name: &str, args: serde_json::Value) -> serde_json::Value {
        self.rpc("tools/call", json!({"name": name, "arguments": args}))
            .await
    }

    async fn status(&self, id: &str) -> serde_json::Value {
        self.tool("get_generation_status", json!({"generation_id": id}))
            .await["structuredContent"]
            .clone()
    }

    async fn terminal(&self, id: &str) -> serde_json::Value {
        timeout(Duration::from_secs(4), async {
            loop {
                let result = self.status(id).await;
                if matches!(
                    result["state"].as_str(),
                    Some("succeeded" | "failed" | "cancelled")
                ) {
                    return result;
                }
                sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap()
    }
}

#[tokio::test]
async fn raster_round_trip_and_character_persistence() {
    let stack = Stack::new(true).await;
    let tools = stack.rpc("tools/list", json!({})).await;
    assert_eq!(tools["tools"].as_array().unwrap().len(), 15);
    assert_eq!(
        stack
            .http
            .get(format!("{}/health", stack.url))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        stack
            .http
            .get(format!("{}/health", stack.url))
            .header(header::HOST, "untrusted.example")
            .bearer_auth("test-token")
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::MISDIRECTED_REQUEST
    );
    let output = stack
        .tool(
            "generate_image",
            json!({"prompt": "A hillside", "seed": 13, "count": 2,
        "loras": [{"id": "style"}]}),
        )
        .await;
    let status = &output["structuredContent"];
    assert_eq!(status["state"], "succeeded", "{output}");
    assert_eq!(status["images"][0]["seed"], 13);
    assert_eq!(status["images"][1]["seed"], 14);
    assert_eq!(output["content"].as_array().unwrap().len(), 3);
    let bytes = STANDARD
        .decode(output["content"][1]["data"].as_str().unwrap())
        .unwrap();
    assert!(bytes.starts_with(b"\x89PNG"));
    {
        let state = stack.mock.state.lock().unwrap();
        assert_eq!(
            state.events,
            ["ollama-unload", "prompt-1", "prompt-2", "comfy-free"]
        );
        let graph = &state.graphs["1"];
        assert_eq!(
            graph["prompt"]["inputs"]["text"],
            "example_style A hillside"
        );
        assert_eq!(graph["haimage_lora_0"]["class_type"], "LoraLoaderModelOnly");
        assert_eq!(graph["haimage_lora_0"]["inputs"]["strength_model"], 0.8);
    }
    let reference = status["images"][0]["id"].as_str().unwrap();
    let registered = stack
        .tool(
            "create_character",
            json!({"character_id": "emma", "name": "Emma",
        "description": "Dark hair", "reference_images": [reference]}),
        )
        .await;
    assert_eq!(
        registered["structuredContent"]["reference_images"][0],
        reference
    );
    let reopened = Storage::new(&stack.jobs.services.settings).unwrap();
    assert_eq!(
        reopened.get(Table::Characters, "emma").unwrap()["reference_images"][0],
        reference
    );
    let edited = stack
        .tool(
            "edit_image",
            json!({"prompt": "A beach", "characters": ["emma"]}),
        )
        .await;
    assert_eq!(
        edited["structuredContent"]["state"], "succeeded",
        "{edited}"
    );
    let graph = stack.mock.state.lock().unwrap().graphs["3"].clone();
    assert_eq!(graph["ref"]["inputs"]["image"], "haimage/reference.png");
    assert!(
        graph["prompt"]["inputs"]["text"]
            .as_str()
            .unwrap()
            .contains("Emma: Dark hair")
    );
}

#[tokio::test]
async fn streaming_proxy_holds_gpu_until_upstream_finishes() {
    let stack = Stack::new(true).await;
    let mut chat = stack
        .http
        .post(format!("{}/api/chat", stack.url))
        .bearer_auth("test-token")
        .json(&json!({"model": "chat", "stream": true}))
        .send()
        .await
        .unwrap();
    assert!(chat.chunk().await.unwrap().is_some());
    let job = stack
        .tool("generate_image", json!({"prompt": "Sea", "wait": false}))
        .await;
    let id = job["structuredContent"]["generation_id"].as_str().unwrap();
    assert_eq!(stack.status(id).await["state"], "queued");
    stack.mock.chat_end.notify_one();
    assert!(chat.text().await.unwrap().contains("true"));
    assert_eq!(stack.terminal(id).await["state"], "succeeded");
    assert_eq!(
        stack.mock.state.lock().unwrap().events,
        [
            "chat-start",
            "chat-end",
            "ollama-unload",
            "prompt-1",
            "comfy-free"
        ]
    );
}

#[tokio::test]
async fn cancellation_drains_and_manual_unload_works_without_automation() {
    let stack = Stack::new(false).await;
    stack.mock.state.lock().unwrap().hold = true;
    let job = stack
        .tool("generate_image", json!({"prompt": "Sea", "wait": false}))
        .await;
    let id = job["structuredContent"]["generation_id"].as_str().unwrap();
    timeout(Duration::from_secs(2), async {
        while stack.mock.state.lock().unwrap().running.is_empty() {
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    let cancelled = stack
        .tool("cancel_generation", json!({"generation_id": id}))
        .await;
    assert_eq!(
        cancelled["structuredContent"]["cancellation_requested"],
        true
    );
    assert_eq!(stack.terminal(id).await["state"], "cancelled");
    assert!(!stack.jobs.services.dirty());
    let freed = stack.tool("free_memory", json!({})).await;
    assert_eq!(freed["structuredContent"], json!({"status": "requested"}));
    {
        let state = stack.mock.state.lock().unwrap();
        assert!(state.loaded);
        assert_eq!(
            state.events,
            [
                "prompt-1",
                "cancel-1",
                "comfy-clear",
                "comfy-interrupt",
                "comfy-free"
            ]
        );
    }
    stack.mock.state.lock().unwrap().reject_free = true;
    let failed = stack.tool("free_memory", json!({})).await;
    assert_eq!(failed["isError"], true);
    assert!(
        failed["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("ComfyUI POST /free failed (503)")
    );
}

#[tokio::test]
async fn restart_recovery_retries_before_proxy_inference() {
    let stack = Stack::new(true).await;
    stack.mock.state.lock().unwrap().reject_free = true;
    let result = stack.tool("generate_image", json!({"prompt": "Sea"})).await;
    assert_eq!(result["structuredContent"]["state"], "failed");
    let services = &stack.jobs.services;
    let marker = services.settings.storage.join("comfy-recovery.json");
    assert!(marker.exists());
    let restarted = Services::new(services.settings.clone()).unwrap();
    assert!(restarted.dirty());
    let rejected = stack
        .http
        .post(format!("{}/api/chat", stack.url))
        .bearer_auth("test-token")
        .json(&json!({"model": "chat"}))
        .send()
        .await
        .unwrap();
    assert_eq!(rejected.status(), StatusCode::SERVICE_UNAVAILABLE);
    stack.mock.state.lock().unwrap().reject_free = false;
    restarted.recover().await.unwrap();
    assert!(!marker.exists());
    assert!(!restarted.dirty());
}

#[tokio::test]
async fn empty_registries_keep_memory_and_reference_tools_available() {
    let stack = Stack::with_config(false, |config| {
        for key in ["workflows", "loras", "default_generate", "default_edit"] {
            config.as_object_mut().unwrap().remove(key);
        }
    })
    .await;
    let tools = stack.rpc("tools/list", json!({})).await;
    let names: HashSet<_> = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    for name in [
        "generate_image",
        "edit_image",
        "get_generation_status",
        "cancel_generation",
    ] {
        assert!(!names.contains(name), "{name} was exposed");
    }
    for name in ["free_memory", "create_character", "get_image"] {
        assert!(names.contains(name), "{name} was missing");
    }
    assert_eq!(
        stack.tool("list_loras", json!({})).await["structuredContent"],
        json!({})
    );
    let empty = stack
        .tool(
            "create_character",
            json!({
                "character_id": "emma", "name": "Emma", "description": "Dark hair"
            }),
        )
        .await;
    assert_eq!(empty["isError"], true);
    assert!(
        empty["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("existing reference image IDs")
    );

    let record = stack
        .jobs
        .storage
        .save(&stack.mock.png, json!({"source": "import"}))
        .unwrap();
    let character = stack
        .tool(
            "create_character",
            json!({
                "character_id": "emma", "name": "Emma", "description": "Dark hair",
                "reference_images": [record["id"]],
            }),
        )
        .await;
    assert_eq!(
        character["structuredContent"]["reference_images"][0],
        record["id"]
    );
    let release = stack.tool("free_memory", json!({})).await;
    assert_eq!(release["structuredContent"], json!({"status": "requested"}));
    assert_eq!(
        stack.mock.state.lock().unwrap().events,
        ["comfy-clear", "comfy-interrupt", "comfy-free"]
    );
}

#[tokio::test]
async fn generation_works_with_an_empty_lora_registry() {
    let stack = Stack::with_config(false, |config| config["loras"] = json!({})).await;
    let generation = stack.tool("generate_image", json!({"prompt": "Sea"})).await;
    assert_eq!(
        generation["structuredContent"]["state"], "succeeded",
        "{generation}"
    );
}

#[tokio::test]
async fn free_memory_preempts_active_and_queued_jobs() {
    let stack = Stack::new(false).await;
    stack.mock.state.lock().unwrap().hold = true;
    let running = stack
        .tool(
            "generate_image",
            json!({
                "prompt": "Sea", "count": 2, "wait": false
            }),
        )
        .await;
    let running_id = running["structuredContent"]["generation_id"]
        .as_str()
        .unwrap();
    timeout(Duration::from_secs(2), async {
        while stack.mock.state.lock().unwrap().running.is_empty() {
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    {
        let mut state = stack.mock.state.lock().unwrap();
        state.pending.insert("external-pending".into());
        state.running.insert("external-running".into());
    }
    let queued = stack
        .tool(
            "generate_image",
            json!({"prompt": "Mountain", "wait": false}),
        )
        .await;
    let queued_id = queued["structuredContent"]["generation_id"]
        .as_str()
        .unwrap();

    let result = timeout(Duration::from_secs(2), stack.tool("free_memory", json!({})))
        .await
        .expect("free_memory waited for the running generation");
    assert_eq!(result["structuredContent"], json!({"status": "requested"}));
    assert_eq!(stack.terminal(running_id).await["state"], "cancelled");
    assert_eq!(stack.terminal(queued_id).await["state"], "cancelled");
    let state = stack.mock.state.lock().unwrap();
    assert!(state.running.is_empty());
    assert!(state.pending.is_empty());
    assert!(state.cancelled.contains("external-running"));
    assert_eq!(state.graphs.len(), 1);
    let operations: Vec<_> = state
        .events
        .iter()
        .filter(|event| event.starts_with("comfy-"))
        .map(String::as_str)
        .collect();
    assert_eq!(operations, ["comfy-clear", "comfy-interrupt", "comfy-free"]);
}

#[tokio::test]
async fn gpu_status_and_generation_use_comfyui_primary_device() {
    let stack = Stack::with_config(false, |config| {
        config["verify_gpu"] = json!(true);
        config["minimum_free_mib"] = json!(6400);
    })
    .await;
    let status = stack.tool("get_gpu_status", json!({})).await;
    assert_eq!(
        status["structuredContent"]["memory"],
        json!({
            "device": "cuda:1 Test 12 GiB GPU", "free_mib": 6500, "total_mib": 12288,
        })
    );
    let generation = stack.tool("generate_image", json!({"prompt": "Sea"})).await;
    assert_eq!(
        generation["structuredContent"]["state"], "succeeded",
        "{generation}"
    );
}
