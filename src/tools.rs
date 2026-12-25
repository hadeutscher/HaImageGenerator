use crate::{
    config::{Adapter, identifier},
    jobs::{EditRequest, GenerationStatus, ImageRequest, JobManager},
    storage::Table,
};
use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use rmcp::{
    ServerHandler,
    handler::server::{router::tool::ToolRouter, tool::schema_for_type, wrapper::Parameters},
    model::{CallToolResult, ContentBlock, Implementation, ServerCapabilities, ServerConfig},
    tool, tool_handler, tool_router,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;

#[derive(Clone)]
pub struct Tools {
    jobs: Arc<JobManager>,
    tool_router: ToolRouter<Self>,
}

#[derive(Deserialize, JsonSchema)]
struct GenerationId {
    generation_id: String,
}

#[derive(Deserialize, JsonSchema)]
struct GenerationQuery {
    generation_id: String,
    #[serde(default)]
    include_images: bool,
}

#[derive(Deserialize, JsonSchema)]
struct ImageId {
    image_id: String,
}

#[derive(Deserialize, JsonSchema)]
struct CharacterId {
    character_id: String,
}

#[derive(Deserialize, JsonSchema)]
struct Page {
    #[serde(default = "page_size")]
    limit: u32,
    #[serde(default)]
    offset: u32,
}

fn page_size() -> u32 {
    20
}

#[derive(Deserialize, JsonSchema)]
struct NewCharacter {
    character_id: String,
    name: String,
    description: String,
    #[serde(default)]
    reference_images: Vec<String>,
    #[serde(default)]
    preferred_loras: Vec<Adapter>,
    metadata: Option<serde_json::Map<String, Value>>,
}

#[derive(Deserialize, JsonSchema)]
struct CharacterUpdate {
    character_id: String,
    name: Option<String>,
    description: Option<String>,
    reference_images: Option<Vec<String>>,
    preferred_loras: Option<Vec<Adapter>>,
    metadata: Option<serde_json::Map<String, Value>>,
}

fn finish(result: Result<CallToolResult>) -> CallToolResult {
    result
        .unwrap_or_else(|error| CallToolResult::error(vec![ContentBlock::text(error.to_string())]))
}

#[tool_router]
impl Tools {
    pub fn new(jobs: Arc<JobManager>) -> Self {
        let mut tool_router = Self::tool_router();
        if jobs.templates.is_empty() {
            for name in [
                "generate_image",
                "edit_image",
                "get_generation_status",
                "cancel_generation",
            ] {
                tool_router.remove_route(name);
            }
        }
        Self { jobs, tool_router }
    }

    fn with_images(&self, metadata: Value, images: &[Value]) -> Result<CallToolResult> {
        let mut result = CallToolResult::structured(metadata);
        for image in images {
            let id = image["id"].as_str().context("Invalid image record")?;
            let (_, bytes) = self.jobs.storage.image(id)?;
            result
                .content
                .push(ContentBlock::image(STANDARD.encode(bytes), "image/png"));
        }
        Ok(result)
    }

    async fn generate(
        &self,
        input: ImageRequest,
        references: Vec<String>,
        edit: bool,
    ) -> Result<CallToolResult> {
        let wait = input.wait;
        let recipe = self.jobs.recipe(input, references, edit)?;
        let job = self.jobs.generate(recipe, wait).await?;
        let status = job.status();
        if wait {
            self.with_images(status.clone(), status["images"].as_array().unwrap())
        } else {
            Ok(CallToolResult::structured(status))
        }
    }

    #[tool(
        description = "Generate images from a standalone prompt. Omit seed for randomness and dimensions for workflow defaults. Use wait=false for a generation ID immediately.",
        output_schema = schema_for_type::<GenerationStatus<'static>>()
    )]
    async fn generate_image(&self, Parameters(input): Parameters<ImageRequest>) -> CallToolResult {
        finish(self.generate(input, vec![], false).await)
    }

    #[tool(
        description = "Edit registered images or use canonical character references in a new scene.",
        output_schema = schema_for_type::<GenerationStatus<'static>>()
    )]
    async fn edit_image(&self, Parameters(input): Parameters<EditRequest>) -> CallToolResult {
        finish(
            self.generate(input.image, input.reference_images, true)
                .await,
        )
    }

    #[tool(description = "Discover registered workflows, capabilities, and reference limits.")]
    fn list_workflows(&self) -> CallToolResult {
        let workflows: serde_json::Map<_, _> = self
            .jobs
            .services
            .settings
            .workflows
            .iter()
            .map(|(name, spec)| (name.clone(), spec.describe()))
            .collect();
        CallToolResult::structured(json!(workflows))
    }

    #[tool(description = "Discover available adapters and compatible model families.")]
    fn list_loras(&self) -> CallToolResult {
        CallToolResult::structured(json!(self.jobs.services.settings.loras))
    }

    #[tool(description = "List stored image metadata.")]
    fn list_images(&self, Parameters(page): Parameters<Page>) -> CallToolResult {
        finish(
            self.jobs
                .storage
                .list(Table::Images, page.limit, page.offset)
                .map(|records| CallToolResult::structured(json!({"result": records}))),
        )
    }

    #[tool(description = "Return a stored PNG as MCP image content along with its metadata.")]
    fn get_image(&self, Parameters(input): Parameters<ImageId>) -> CallToolResult {
        finish(
            self.jobs
                .storage
                .get(Table::Images, &input.image_id)
                .and_then(|record| self.with_images(record.clone(), &[record])),
        )
    }

    #[tool(
        description = "Check a running or recent generation. Optionally return completed images inline.",
        output_schema = schema_for_type::<GenerationStatus<'static>>()
    )]
    fn get_generation_status(
        &self,
        Parameters(input): Parameters<GenerationQuery>,
    ) -> CallToolResult {
        finish(self.jobs.get(&input.generation_id).and_then(|job| {
            let status = job.status();
            if input.include_images {
                self.with_images(status.clone(), status["images"].as_array().unwrap())
            } else {
                Ok(CallToolResult::structured(status))
            }
        }))
    }

    #[tool(description = "Request cancellation of a queued or running generation.")]
    fn cancel_generation(&self, Parameters(input): Parameters<GenerationId>) -> CallToolResult {
        finish(self.jobs.get(&input.generation_id).map(|job| {
            if !job.finished() {
                job.cancel.cancel();
            }
            let mut status = job.status();
            status["cancellation_requested"] = json!(job.cancel.is_cancelled());
            CallToolResult::structured(status)
        }))
    }

    #[tool(description = "Report GPU availability, loaded Ollama models, and scheduler state.")]
    async fn get_gpu_status(&self) -> CallToolResult {
        let services = &self.jobs.services;
        let mut status =
            json!({"busy": services.gpu.try_lock().is_err(), "recovery_pending": services.dirty()});
        let (memory, models, queue) =
            tokio::join!(services.memory(), services.models(), services.idle());
        let memory = memory.map(|value| match value {
            Some((free, total)) => json!({"free_mib": free, "total_mib": total}),
            None => Value::Null,
        });
        for (field, result) in [
            ("memory", memory),
            ("ollama_models", models.map(|value| json!(value))),
            ("comfy_idle", queue.map(|value| json!(value))),
        ] {
            match result {
                Ok(value) => status[field] = value,
                Err(error) => status[format!("{field}_error")] = json!(error.to_string()),
            }
        }
        CallToolResult::structured(status)
    }

    #[tool(
        description = "Ask ComfyUI to unload models and free cached memory. Return when ComfyUI accepts the request."
    )]
    async fn free_memory(&self) -> CallToolResult {
        let services = &self.jobs.services;
        let _gpu = services.gpu.lock().await;
        finish(
            services
                .free_comfy_memory()
                .await
                .map(|_| CallToolResult::structured(json!({"status": "requested"}))),
        )
    }

    async fn register_character(&self, mut input: NewCharacter) -> Result<CallToolResult> {
        ensure!(identifier(&input.character_id), "Invalid character ID");
        validate_character_text(&input.name, &input.description)?;
        self.jobs.validate_adapters(&input.preferred_loras)?;
        if input.reference_images.is_empty() {
            ensure!(
                !self.jobs.templates.is_empty(),
                "Provide existing reference image IDs when no workflows are configured"
            );
            let request = ImageRequest {
                prompt: format!("Character reference portrait. {}", input.description),
                workflow: None,
                characters: vec![],
                loras: input.preferred_loras.clone(),
                width: None,
                height: None,
                seed: None,
                count: 1,
                wait: true,
            };
            let recipe = self.jobs.recipe(request, vec![], false)?;
            let job = self.jobs.generate(recipe, true).await?;
            let status = job.status();
            ensure!(
                status["state"] == "succeeded",
                "{}",
                status["error"]
                    .as_str()
                    .unwrap_or("No reference image was generated")
            );
            input.reference_images = status["images"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|image| image["id"].as_str().map(str::to_owned))
                .collect();
        }
        validate_references(&input.reference_images)?;
        let record = json!({"id": input.character_id, "name": input.name, "description": input.description,
            "reference_images": input.reference_images, "preferred_loras": input.preferred_loras,
            "metadata": input.metadata.unwrap_or_default()});
        self.jobs
            .storage
            .character(&input.character_id, &record, true)?;
        Ok(CallToolResult::structured(record))
    }

    #[tool(
        description = "Register canonical references. With a default generation workflow, you can omit image IDs to generate an initial portrait."
    )]
    async fn create_character(
        &self,
        Parameters(input): Parameters<NewCharacter>,
    ) -> CallToolResult {
        finish(self.register_character(input).await)
    }

    #[tool(description = "Read a character's appearance and canonical reference IDs.")]
    fn get_character(&self, Parameters(input): Parameters<CharacterId>) -> CallToolResult {
        finish(
            self.jobs
                .storage
                .get(Table::Characters, &input.character_id)
                .map(CallToolResult::structured),
        )
    }

    #[tool(description = "Discover stored characters.")]
    fn list_characters(&self, Parameters(page): Parameters<Page>) -> CallToolResult {
        finish(
            self.jobs
                .storage
                .list(Table::Characters, page.limit, page.offset)
                .map(|records| CallToolResult::structured(json!({"result": records}))),
        )
    }

    #[tool(
        description = "Update supplied character fields. Supply reference IDs to replace canonical references."
    )]
    fn update_character(&self, Parameters(input): Parameters<CharacterUpdate>) -> CallToolResult {
        finish((|| {
            let mut record = self
                .jobs
                .storage
                .get(Table::Characters, &input.character_id)?;
            if let Some(name) = input.name {
                record["name"] = json!(name);
            }
            if let Some(description) = input.description {
                record["description"] = json!(description);
            }
            validate_character_text(
                record["name"].as_str().unwrap_or_default(),
                record["description"].as_str().unwrap_or_default(),
            )?;
            if let Some(references) = input.reference_images {
                validate_references(&references)?;
                record["reference_images"] = json!(references);
            }
            if let Some(adapters) = input.preferred_loras {
                self.jobs.validate_adapters(&adapters)?;
                record["preferred_loras"] = json!(adapters);
            }
            if let Some(metadata) = input.metadata {
                record["metadata"] = json!(metadata);
            }
            self.jobs
                .storage
                .character(&input.character_id, &record, false)?;
            Ok(CallToolResult::structured(record))
        })())
    }

    #[tool(description = "Remove a character registration while keeping its images available.")]
    fn delete_character(&self, Parameters(input): Parameters<CharacterId>) -> CallToolResult {
        finish(
            self.jobs
                .storage
                .delete_character(&input.character_id)
                .map(|deleted| {
                    CallToolResult::structured(
                        json!({"id": input.character_id, "deleted": deleted}),
                    )
                }),
        )
    }
}

fn validate_character_text(name: &str, description: &str) -> Result<()> {
    ensure!(
        [name, description]
            .iter()
            .all(|value| (1..=16000).contains(&value.chars().count())),
        "Name and description must contain 1 to 16000 characters"
    );
    Ok(())
}

fn validate_references(references: &[String]) -> Result<()> {
    ensure!(
        (1..=12).contains(&references.len()),
        "A character needs between 1 and 12 reference images"
    );
    Ok(())
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for Tools {
    fn get_info(&self) -> ServerConfig {
        let instructions = if self.jobs.templates.is_empty() {
            "Manage stored images and character references, or release ComfyUI memory."
        } else {
            "Use standalone visual prompts. Discover workflows, LoRAs and canonical characters first."
        };
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new(
                "HaImageGenerator",
                env!("CARGO_PKG_VERSION"),
            ))
            .with_instructions(instructions)
    }
}
