mod config;
mod jobs;
mod services;
mod storage;
mod tools;

use crate::{
    config::Settings, jobs::JobManager, services::Services, storage::Storage, tools::Tools,
};
use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    body::{Body, to_bytes},
    extract::{Request, State},
    http::{HeaderValue, StatusCode, header, uri::Authority},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::get,
};
use clap::Parser;
use futures_util::StreamExt;
use rmcp::transport::streamable_http_server::{
    StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
};
use serde_json::json;
use std::{
    fs::File,
    io::Read,
    net::{IpAddr, SocketAddr},
    path::{Path, PathBuf},
    sync::Arc,
};
use subtle::ConstantTimeEq;
use tokio_util::sync::CancellationToken;

const MAX_PROXY_BODY: usize = 32 * 1024 * 1024;

#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Config file path. Defaults to HaImage/config.json in the OS config directory.
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long, default_value = "127.0.0.1")]
    host: IpAddr,
    #[arg(long, default_value_t = 8765)]
    port: u16,
    #[arg(long)]
    allow_host: Vec<String>,
    #[arg(long)]
    import_image: Option<PathBuf>,
}

#[derive(Clone)]
struct Access {
    bearer: Option<Vec<u8>>,
    allowed: Vec<Authority>,
}

impl Access {
    fn new(token: &str, allowed: &[String]) -> Result<Self> {
        let allowed = allowed
            .iter()
            .map(|value| {
                value
                    .parse::<Authority>()
                    .with_context(|| format!("Invalid allowed host {value}"))
            })
            .collect::<Result<_>>()?;
        let bearer = (!token.is_empty()).then(|| format!("Bearer {token}").into_bytes());
        Ok(Self { bearer, allowed })
    }

    fn allows_host(&self, host: &Authority) -> bool {
        let name = host.host().trim_matches(['[', ']']);
        name.eq_ignore_ascii_case("localhost")
            || matches!(name, "127.0.0.1" | "::1")
            || self.allowed.iter().any(|allowed| {
                allowed.host().eq_ignore_ascii_case(host.host())
                    && allowed
                        .port_u16()
                        .is_none_or(|port| Some(port) == host.port_u16())
            })
    }
}

fn error(status: StatusCode, message: impl Into<String>) -> Response {
    (status, Json(json!({"error": message.into()}))).into_response()
}

async fn authorize(State(access): State<Access>, request: Request, next: Next) -> Response {
    let host = request
        .headers()
        .get(header::HOST)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<Authority>().ok())
        .or_else(|| request.uri().authority().cloned());
    let Some(host) = host.filter(|host| access.allows_host(host)) else {
        return error(StatusCode::MISDIRECTED_REQUEST, "Invalid Host header");
    };
    if let Some(origin) = request.headers().get(header::ORIGIN) {
        let valid = origin
            .to_str()
            .ok()
            .and_then(|origin| reqwest::Url::parse(origin).ok())
            .is_some_and(|origin| {
                matches!(origin.scheme(), "http" | "https")
                    && origin.path() == "/"
                    && origin.query().is_none()
                    && origin.fragment().is_none()
                    && origin.username().is_empty()
                    && origin.password().is_none()
                    && origin
                        .host_str()
                        .is_some_and(|name| name.eq_ignore_ascii_case(host.host()))
                    && origin.port_or_known_default()
                        == host.port_u16().or_else(|| {
                            if origin.scheme() == "https" {
                                Some(443)
                            } else {
                                Some(80)
                            }
                        })
            });
        if !valid {
            return error(StatusCode::FORBIDDEN, "Invalid Origin header");
        }
    }
    if let Some(token) = &access.bearer {
        let header = request
            .headers()
            .get(header::AUTHORIZATION)
            .map(HeaderValue::as_bytes)
            .unwrap_or_default();
        if !bool::from(token.as_slice().ct_eq(header)) {
            let mut response = error(StatusCode::UNAUTHORIZED, "Bearer token required");
            response
                .headers_mut()
                .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
            return response;
        }
    }
    next.run(request).await
}

async fn health(State(jobs): State<Arc<JobManager>>) -> Json<serde_json::Value> {
    let degraded = jobs.services.dirty() && jobs.services.gpu.try_lock().is_ok();
    Json(
        json!({"status": if degraded { "degraded" } else { "ok" }, "workflows": jobs.templates.len()}),
    )
}

async fn ollama(State(jobs): State<Arc<JobManager>>, request: Request) -> Response {
    let services = &jobs.services;
    let (parts, body) = request.into_parts();
    let path = parts.uri.path();
    let inference = matches!(
        path,
        "/api/chat" | "/api/generate" | "/api/embed" | "/api/embeddings"
    );
    if !inference
        && !matches!(
            path,
            "/" | "/api/tags" | "/api/version" | "/api/ps" | "/api/show"
        )
    {
        return error(StatusCode::NOT_FOUND, "Unsupported Ollama endpoint");
    }
    let Ok(body) = to_bytes(body, MAX_PROXY_BODY).await else {
        return error(StatusCode::PAYLOAD_TOO_LARGE, "Ollama request too large");
    };
    let Ok(mut url) = services.ollama_url(path) else {
        return error(StatusCode::BAD_GATEWAY, "Invalid Ollama URL");
    };
    url.set_query(parts.uri.query());
    let guard = if inference {
        let lock = services.gpu.clone().lock_owned().await;
        if let Err(failure) = services.recover().await {
            return error(StatusCode::SERVICE_UNAVAILABLE, failure.to_string());
        }
        Some(lock)
    } else {
        None
    };
    let mut upstream = services
        .client
        .request(parts.method, url)
        .body(body)
        .timeout(services.settings.inference_timeout);
    if let Some(content_type) = parts.headers.get(header::CONTENT_TYPE) {
        upstream = upstream.header(header::CONTENT_TYPE, content_type);
    }
    let Ok(upstream) = upstream.send().await else {
        return error(StatusCode::BAD_GATEWAY, "Ollama is unavailable");
    };
    let mut response = Response::builder().status(upstream.status());
    if let Some(content_type) = upstream.headers().get(header::CONTENT_TYPE) {
        response = response.header(header::CONTENT_TYPE, content_type);
    }
    // Keep the scheduler guard alive through the response body, including early disconnect.
    let stream = upstream.bytes_stream().map(move |chunk| {
        let _hold = &guard;
        chunk.map_err(|_| std::io::Error::other("Ollama response stream failed"))
    });
    response
        .body(Body::from_stream(stream))
        .expect("valid upstream headers")
}

fn app(jobs: Arc<JobManager>, access: Access, shutdown: CancellationToken) -> Router {
    let tools = Tools::new(jobs.clone());
    // The outer middleware validates both MCP and proxy requests against the same policy.
    let config = StreamableHttpServerConfig::default()
        .disable_allowed_hosts()
        .disable_allowed_origins()
        .with_legacy_session_mode(false)
        .with_json_response(true)
        .with_cancellation_token(shutdown)
        .with_max_request_body_bytes(4 * 1024 * 1024);
    let mcp = StreamableHttpService::new(
        move || Ok(tools.clone()),
        Arc::new(LocalSessionManager::default()),
        config,
    );
    Router::new()
        .route_service("/mcp", mcp)
        .route("/health", get(health))
        .route("/", get(ollama))
        .route("/api/{route}", get(ollama).post(ollama))
        .with_state(jobs)
        .layer(middleware::from_fn_with_state(access, authorize))
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        if let Ok(mut term) = signal(SignalKind::terminate()) {
            tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = term.recv() => {} }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .init();
    let args = Args::parse();
    let config = config::config_path(args.config)?;
    let settings = Arc::new(Settings::read(&config)?);
    if let Some(image) = args.import_image {
        let storage = Storage::new(&settings)?;
        let mut data = Vec::new();
        File::open(image)?
            .take((storage.max_bytes as u64).saturating_add(1))
            .read_to_end(&mut data)?;
        println!("{}", storage.save(&data, json!({"source": "import"}))?);
        return Ok(());
    }
    let token = std::env::var("HAIMAGE_TOKEN").unwrap_or_default();
    ensure!(
        args.host.is_loopback() || (token.chars().count() >= 32 && !args.allow_host.is_empty()),
        "Non-loopback binding requires HAIMAGE_TOKEN (at least 32 characters) and --allow-host"
    );
    let access = Access::new(&token, &args.allow_host)?;
    let templates = settings.load_workflows(config.parent().unwrap_or(Path::new(".")))?;
    let storage = Storage::new(&settings)?;
    let services = Arc::new(Services::new(settings)?);
    let shutdown = CancellationToken::new();
    let jobs = Arc::new(JobManager::new(
        services,
        storage,
        templates,
        shutdown.clone(),
    ));
    let router = app(jobs.clone(), access, shutdown.clone());
    let listener = tokio::net::TcpListener::bind(SocketAddr::new(args.host, args.port)).await?;
    tracing::info!(address = %listener.local_addr()?, "HaImageGenerator listening");
    let server = axum::serve(listener, router).with_graceful_shutdown(async move {
        shutdown_signal().await;
        shutdown.cancel();
    });
    server.await?;
    jobs.drain().await;
    Ok(())
}

#[cfg(test)]
mod tests;
