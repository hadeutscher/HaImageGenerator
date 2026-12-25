use crate::config::Settings;
use anyhow::{Context, Result, anyhow, bail, ensure};
use futures_util::StreamExt;
use reqwest::{Client, Method, Response, StatusCode, Url, multipart};
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{
    fs,
    process::Command,
    sync::{Mutex, Notify},
    time::{Instant, sleep, timeout},
};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

#[derive(Debug)]
pub struct GenerationCancelled;

impl std::fmt::Display for GenerationCancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Generation cancelled")
    }
}

impl std::error::Error for GenerationCancelled {}

#[derive(serde::Serialize)]
pub struct GpuMemory {
    free_mib: u64,
    total_mib: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    device: Option<String>,
}

#[derive(serde::Deserialize)]
struct ComfyDevice {
    name: String,
    #[serde(rename = "type")]
    kind: String,
    vram_total: u64,
    vram_free: u64,
    #[serde(default)]
    torch_vram_free: u64,
}

pub struct Services {
    pub settings: Arc<Settings>,
    pub client: Client,
    pub gpu: Arc<Mutex<()>>,
    pub comfy_submission: Mutex<()>,
    dirty: AtomicBool,
    marker: PathBuf,
}

impl Services {
    pub fn new(settings: Arc<Settings>) -> Result<Self> {
        let marker = settings.storage.join("comfy-recovery.json");
        let dirty = marker.try_exists()?;
        let client = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(settings.request_timeout)
            .build()?;
        Ok(Self {
            settings,
            client,
            gpu: Arc::new(Mutex::new(())),
            comfy_submission: Mutex::new(()),
            dirty: AtomicBool::new(dirty),
            marker,
        })
    }

    pub fn dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    pub fn ollama_url(&self, path: &str) -> Result<Url> {
        Ok(self.settings.ollama_url.join(path)?)
    }

    async fn request(
        &self,
        comfy: bool,
        method: Method,
        path: &str,
        body: Option<Value>,
    ) -> Result<Response> {
        let (service, base) = if comfy {
            ("ComfyUI", &self.settings.comfy_url)
        } else {
            ("Ollama", &self.settings.ollama_url)
        };
        let url = base.join(path)?;
        let retries = if method == Method::GET {
            self.settings.retries
        } else {
            0
        };
        for attempt in 0..=retries {
            let mut request = self.client.request(method.clone(), url.clone());
            if let Some(body) = &body {
                request = request.json(body);
            }
            match request.send().await {
                Ok(response) if response.status().is_success() => return Ok(response),
                Ok(response) if !response.status().is_server_error() || attempt == retries => {
                    bail!(
                        "{service} {method} {path} failed ({})",
                        response.status().as_u16()
                    )
                }
                Err(error) if attempt == retries => {
                    let reason = if error.is_timeout() {
                        "timed out"
                    } else {
                        "connection failed"
                    };
                    bail!("{service} {method} {path} {reason}");
                }
                _ => {
                    sleep(
                        self.settings
                            .poll_interval
                            .saturating_mul(1 << attempt)
                            .min(Duration::from_secs(4)),
                    )
                    .await
                }
            }
        }
        unreachable!()
    }

    async fn get(&self, comfy: bool, path: &str) -> Result<Value> {
        Ok(self
            .request(comfy, Method::GET, path, None)
            .await?
            .json()
            .await?)
    }

    async fn post(&self, comfy: bool, path: &str, body: Value) -> Result<Response> {
        self.request(comfy, Method::POST, path, Some(body)).await
    }

    pub async fn models(&self) -> Result<Vec<Value>> {
        self.get(false, "/api/ps").await?["models"]
            .as_array()
            .cloned()
            .context("Invalid Ollama model list")
    }

    pub async fn idle(&self) -> Result<bool> {
        let queue = self.get(true, "/queue").await?;
        let running = queue["queue_running"]
            .as_array()
            .context("Invalid ComfyUI running queue")?;
        let pending = queue["queue_pending"]
            .as_array()
            .context("Invalid ComfyUI pending queue")?;
        Ok(running.is_empty() && pending.is_empty())
    }

    pub async fn memory(&self) -> Result<Option<GpuMemory>> {
        if !self.settings.verify_gpu {
            return Ok(None);
        }
        if let Some(index) = self.settings.gpu_index {
            return self.nvidia_memory(index).await.map(Some);
        }

        let stats = self.get(true, "/system_stats").await?;
        let primary = stats["devices"]
            .get(0)
            .context("ComfyUI reported no primary device")?;
        let device: ComfyDevice = serde_json::from_value(primary.clone())
            .context("Invalid ComfyUI primary device statistics")?;
        if device.kind == "cpu" {
            return Ok(None);
        }
        const MIB: u64 = 1024 * 1024;
        // On discrete devices ComfyUI counts reclaimable PyTorch cache as free.
        // Exclude that cache to measure memory available to other GPU processes.
        let free = if device.kind == "mps" {
            device.vram_free
        } else {
            device.vram_free.saturating_sub(device.torch_vram_free)
        };
        Ok(Some(GpuMemory {
            free_mib: free.min(device.vram_total) / MIB,
            total_mib: device.vram_total / MIB,
            device: Some(device.name),
        }))
    }

    async fn nvidia_memory(&self, index: u32) -> Result<GpuMemory> {
        let mut command = Command::new("nvidia-smi");
        command.kill_on_drop(true).args([
            "-i",
            &index.to_string(),
            "--query-gpu=memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ]);
        let output = timeout(self.settings.request_timeout, command.output())
            .await
            .context("nvidia-smi timed out")?
            .context("nvidia-smi is required for GPU memory verification")?;
        ensure!(
            output.status.success(),
            "Unable to read GPU memory from nvidia-smi"
        );
        let result = std::str::from_utf8(&output.stdout)?.trim();
        let (free, total) = result
            .split_once(',')
            .context("Invalid nvidia-smi memory output")?;
        Ok(GpuMemory {
            free_mib: free.trim().parse()?,
            total_mib: total.trim().parse()?,
            device: None,
        })
    }

    async fn wait_memory(&self, required: u64) -> Result<Option<u64>> {
        while let Some(GpuMemory {
            free_mib: free,
            total_mib: total,
            ..
        }) = self.memory().await?
        {
            if free >= required {
                tracing::info!(free_mib = free, total_mib = total, "GPU memory available");
                return Ok(Some(free));
            }
            ensure!(
                required <= total,
                "Configured free-memory threshold exceeds GPU capacity"
            );
            sleep(self.settings.poll_interval).await;
        }
        Ok(None)
    }

    pub async fn prepare(&self) -> Result<Option<u64>> {
        ensure!(
            self.idle().await?,
            "ComfyUI already has running or queued work"
        );
        timeout(self.settings.recovery_timeout, async {
            if self.settings.unload_models {
                for model in self.models().await? {
                    let name = model["name"]
                        .as_str()
                        .or_else(|| model["model"].as_str())
                        .context("Ollama returned a model without a name")?;
                    tracing::info!(model = name, "Requesting Ollama unload");
                    self.post(
                        false,
                        "/api/generate",
                        json!({"model": name, "keep_alive": 0, "stream": false}),
                    )
                    .await?;
                }
                while !self.models().await?.is_empty() {
                    sleep(self.settings.poll_interval).await;
                }
            }
            self.wait_memory(self.settings.minimum_free_mib).await
        })
        .await
        .context("GPU preparation timed out")?
    }

    async fn mark_busy(&self, baseline: Option<u64>) -> Result<()> {
        if !self.dirty() {
            let temporary = self.marker.with_extension("tmp");
            fs::write(&temporary, serde_json::to_vec(&baseline)?).await?;
            fs::rename(temporary, &self.marker).await?;
            self.dirty.store(true, Ordering::Release);
        }
        Ok(())
    }

    async fn free_comfy_memory(&self) -> Result<()> {
        tracing::info!("Requesting ComfyUI model unload and cache release");
        self.post(
            true,
            "/free",
            json!({"unload_models": true, "free_memory": true}),
        )
        .await?;
        Ok(())
    }

    pub async fn interrupt_and_free_comfy_memory(&self) -> Result<()> {
        let clear = self.post(true, "/queue", json!({"clear": true})).await;
        let interrupt = self.post(true, "/interrupt", json!({})).await;
        let free = self.free_comfy_memory().await;
        clear?;
        interrupt?;
        free
    }

    pub async fn recover(&self) -> Result<()> {
        if !self.dirty() {
            return Ok(());
        }
        timeout(self.settings.recovery_timeout, async {
            while !self.idle().await? {
                sleep(self.settings.poll_interval).await;
            }
            if self.settings.unload_models {
                let baseline: Option<u64> = serde_json::from_slice(&fs::read(&self.marker).await?)?;
                self.free_comfy_memory().await?;
                self.wait_memory(
                    self.settings.minimum_free_mib.max(
                        baseline
                            .unwrap_or_default()
                            .saturating_sub(self.settings.release_tolerance_mib),
                    ),
                )
                .await?;
            }
            Ok::<_, anyhow::Error>(())
        })
        .await
        .context("ComfyUI drain or GPU memory recovery timed out")??;
        fs::remove_file(&self.marker).await?;
        self.dirty.store(false, Ordering::Release);
        Ok(())
    }

    pub async fn upload(&self, data: Vec<u8>) -> Result<String> {
        let part = multipart::Part::bytes(data)
            .file_name(format!("{}.png", Uuid::new_v4().simple()))
            .mime_str("image/png")?;
        let form = multipart::Form::new()
            .text("type", "input")
            .text("subfolder", "haimage")
            .part("image", part);
        let response = self
            .client
            .post(self.settings.comfy_url.join("/upload/image")?)
            .multipart(form)
            .send()
            .await?;
        ensure!(
            response.status().is_success(),
            "ComfyUI image upload failed ({})",
            response.status()
        );
        let result: Value = response.json().await?;
        let name = result["name"]
            .as_str()
            .context("Invalid ComfyUI upload response")?;
        Ok(
            match result["subfolder"]
                .as_str()
                .filter(|value| !value.is_empty())
            {
                Some(subfolder) => format!("{subfolder}/{name}"),
                None => name.to_owned(),
            },
        )
    }

    async fn cancel(&self, id: &str) -> Result<()> {
        let url = self
            .settings
            .comfy_url
            .join(&format!("/api/jobs/{id}/cancel"))?;
        let response = self.client.post(url).send().await?;
        if matches!(
            response.status(),
            StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED
        ) {
            self.post(true, "/queue", json!({"delete": [id]})).await?;
        } else {
            ensure!(
                response.status().is_success(),
                "ComfyUI cancellation failed ({})",
                response.status()
            );
        }
        Ok(())
    }

    pub async fn execute(
        &self,
        graph: Value,
        baseline: Option<u64>,
        cancellation: &CancellationToken,
        deadline: Instant,
    ) -> Result<(Value, String)> {
        let client_id = Uuid::new_v4().to_string();
        let requested = Uuid::new_v4().to_string();
        let started = Instant::now();
        let mut ws_url = self.settings.comfy_url.join("/ws")?;
        let scheme = if ws_url.scheme() == "https" {
            "wss"
        } else {
            "ws"
        };
        ws_url
            .set_scheme(scheme)
            .map_err(|_| anyhow!("Invalid WebSocket URL"))?;
        ws_url.query_pairs_mut().append_pair("clientId", &client_id);
        let events = Arc::new(Notify::new());
        let listener = {
            let events = events.clone();
            let connect_timeout = self.settings.request_timeout;
            tokio::spawn(async move {
                if let Ok(Ok((mut socket, _))) = timeout(
                    connect_timeout,
                    tokio_tungstenite::connect_async(ws_url.as_str()),
                )
                .await
                {
                    while let Some(Ok(message)) = socket.next().await {
                        if message.is_text() {
                            events.notify_one();
                        }
                    }
                }
            })
        };
        let mut prompt_id = requested.clone();
        let mut submitted = false;
        let execution = async {
            let response: Value = {
                let _submission = self.comfy_submission.lock().await;
                ensure!(!cancellation.is_cancelled(), GenerationCancelled);
                self.mark_busy(baseline).await?;
                submitted = true;
                self.post(true, "/prompt", json!({"prompt": graph, "client_id": client_id,
                    "prompt_id": requested})).await?.json().await?
            };
            let id = response["prompt_id"].as_str().filter(|s| !s.is_empty() && s.len() <= 128
                && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'))
                .context("ComfyUI returned an invalid prompt ID")?;
            prompt_id = id.to_owned();
            tracing::info!(%id, "Submitted ComfyUI prompt");
            let wait = async {
                loop {
                    let history = self.get(true, &format!("/history/{id}")).await?;
                    if let Some(entry) = history.get(id) {
                        ensure!(entry["status"]["status_str"].as_str().is_none_or(|status| status == "success"),
                            "ComfyUI execution failed for prompt {id}");
                        return entry.get("outputs").cloned().context("ComfyUI returned no outputs");
                    }
                    tokio::select! {
                        _ = sleep(self.settings.poll_interval) => {},
                        _ = events.notified() => {},
                    }
                }
            };
            tokio::select! {
                biased;
                _ = cancellation.cancelled() => Err(GenerationCancelled.into()),
                outcome = tokio::time::timeout_at(deadline, wait) => outcome.context("ComfyUI execution timed out")?,
            }
        }.await;
        listener.abort();
        if submitted
            && execution.is_err()
            && let Err(error) = self.cancel(&prompt_id).await
        {
            tracing::warn!(%error, %prompt_id, "ComfyUI cancellation failed");
        }
        tracing::info!(%prompt_id, seconds = started.elapsed().as_secs_f64(), "ComfyUI prompt finished");
        Ok((execution?, prompt_id))
    }

    pub async fn image(&self, descriptor: &Value) -> Result<Vec<u8>> {
        let kind = descriptor["type"]
            .as_str()
            .filter(|kind| matches!(*kind, "output" | "temp"))
            .context("ComfyUI returned an unsupported image type")?;
        let filename = descriptor["filename"]
            .as_str()
            .context("ComfyUI image has no filename")?;
        let subfolder = descriptor["subfolder"].as_str().unwrap_or_default();
        let mut response = self
            .client
            .get(self.settings.comfy_url.join("/view")?)
            .query(&[
                ("type", kind),
                ("filename", filename),
                ("subfolder", subfolder),
            ])
            .send()
            .await?;
        ensure!(
            response.status().is_success(),
            "ComfyUI image retrieval failed ({})",
            response.status()
        );
        let mut data = Vec::new();
        while let Some(chunk) = response.chunk().await? {
            ensure!(
                data.len() + chunk.len() <= self.settings.max_image_bytes,
                "ComfyUI image exceeds the configured size limit"
            );
            data.extend_from_slice(&chunk);
        }
        Ok(data)
    }
}
