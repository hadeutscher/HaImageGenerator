use crate::{
    config::{Adapter, Recipe, identifier},
    services::{GenerationCancelled, Services},
    storage::{Storage, Table},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet},
    sync::{Arc, Mutex},
};
use tokio::sync::watch;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

pub struct Generation {
    pub id: String,
    pub cancel: CancellationToken,
    status: Mutex<Snapshot>,
    done: watch::Sender<bool>,
}

#[derive(schemars::JsonSchema, serde::Serialize)]
struct Snapshot {
    state: &'static str,
    images: Vec<Value>,
    error: Option<String>,
}

#[derive(schemars::JsonSchema, serde::Serialize)]
pub struct GenerationStatus<'a> {
    generation_id: &'a str,
    #[serde(flatten)]
    snapshot: &'a Snapshot,
}

impl Generation {
    fn new() -> Self {
        Self {
            id: Uuid::new_v4().simple().to_string(),
            cancel: CancellationToken::new(),
            status: Mutex::new(Snapshot {
                state: "queued",
                images: vec![],
                error: None,
            }),
            done: watch::channel(false).0,
        }
    }

    pub fn status(&self) -> Value {
        let status = self.status.lock().unwrap();
        json!(GenerationStatus {
            generation_id: &self.id,
            snapshot: &status
        })
    }

    pub fn finished(&self) -> bool {
        *self.done.borrow()
    }

    pub async fn wait(&self) {
        let _ = self.done.subscribe().wait_for(|done| *done).await;
    }
}

pub struct JobManager {
    pub services: Arc<Services>,
    pub storage: Storage,
    pub templates: BTreeMap<String, Value>,
    jobs: Mutex<indexmap::IndexMap<String, Arc<Generation>>>,
    shutdown: CancellationToken,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
pub struct ImageRequest {
    pub prompt: String,
    pub workflow: Option<String>,
    #[serde(default)]
    pub characters: Vec<String>,
    #[serde(default)]
    pub loras: Vec<Adapter>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub seed: Option<u64>,
    #[serde(default = "one")]
    pub count: u8,
    #[serde(default = "yes")]
    pub wait: bool,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
pub struct EditRequest {
    #[serde(flatten)]
    pub image: ImageRequest,
    #[serde(default)]
    pub reference_images: Vec<String>,
}

fn one() -> u8 {
    1
}
fn yes() -> bool {
    true
}

impl JobManager {
    pub fn new(
        services: Arc<Services>,
        storage: Storage,
        templates: BTreeMap<String, Value>,
        shutdown: CancellationToken,
    ) -> Self {
        Self {
            services,
            storage,
            templates,
            jobs: Mutex::new(indexmap::IndexMap::new()),
            shutdown,
        }
    }

    pub fn get(&self, id: &str) -> Result<Arc<Generation>> {
        ensure!(identifier(id), "Invalid generation ID");
        self.jobs
            .lock()
            .unwrap()
            .get(id)
            .cloned()
            .context("Unknown generation ID")
    }

    pub async fn drain(&self) {
        let jobs: Vec<_> = self.jobs.lock().unwrap().values().cloned().collect();
        for job in jobs {
            job.wait().await;
        }
    }

    pub fn validate_adapters(&self, adapters: &[Adapter]) -> Result<()> {
        ensure!(adapters.len() <= 8, "At most eight LoRAs may be requested");
        for adapter in adapters {
            ensure!(
                self.services.settings.loras.contains_key(&adapter.id),
                "Unknown LoRA {}",
                adapter.id
            );
            ensure!(
                [adapter.strength, adapter.clip_strength]
                    .into_iter()
                    .flatten()
                    .all(|value| (-4.0..=4.0).contains(&value)),
                "Invalid LoRA strength"
            );
        }
        Ok(())
    }

    pub fn recipe(
        &self,
        input: ImageRequest,
        references: Vec<String>,
        edit: bool,
    ) -> Result<Recipe> {
        ensure!(
            (1..=16000).contains(&input.prompt.chars().count()),
            "Prompt must contain 1 to 16000 characters"
        );
        ensure!(
            (1..=8).contains(&input.count),
            "Count must be between 1 and 8"
        );
        ensure!(
            input.characters.len() <= 12 && references.len() <= 12,
            "Too many characters or references"
        );
        self.validate_adapters(&input.loras)?;
        let mut references = references;
        let mut preferred = Vec::new();
        let mut prompt = input.prompt;
        if !input.characters.is_empty() {
            prompt.push_str("\nCharacter appearance:");
        }
        for character in input.characters {
            let record = self.storage.get(Table::Characters, &character)?;
            let mut ids: Vec<String> = serde_json::from_value(record["reference_images"].clone())?;
            references.append(&mut ids);
            let mut adapters: Vec<Adapter> =
                serde_json::from_value(record["preferred_loras"].clone())?;
            preferred.append(&mut adapters);
            let name = record["name"].as_str().context("Invalid character name")?;
            let description = record["description"]
                .as_str()
                .context("Invalid character description")?;
            prompt.push_str(&format!("\n{name}: {description}"));
        }
        let mut seen = HashSet::new();
        references.retain(|id| seen.insert(id.clone()));
        let settings = &self.services.settings;
        let workflow = input
            .workflow
            .or_else(|| {
                if edit || !references.is_empty() {
                    settings.default_edit.clone()
                } else {
                    settings.default_generate.clone()
                }
            })
            .context("Select a registered workflow")?;
        let spec = settings
            .workflows
            .get(&workflow)
            .context("Select a registered workflow")?;
        spec.validate_references(references.len(), edit)?;
        for id in &references {
            self.storage.get(Table::Images, id)?;
        }
        let adapters = spec
            .loras
            .iter()
            .cloned()
            .chain(preferred)
            .chain(input.loras)
            .map(|adapter| (adapter.id.clone(), adapter))
            .collect();
        let seeds = (0..input.count)
            .map(|index| match input.seed {
                Some(seed) => seed.wrapping_add(u64::from(index)),
                None => rand::random(),
            })
            .collect();
        let recipe = Recipe {
            workflow,
            prompt,
            width: input.width,
            height: input.height,
            adapters,
            seeds,
            references,
        };
        spec.render(
            &self.templates[&recipe.workflow],
            &recipe,
            recipe.seeds[0],
            &[],
            &settings.loras,
        )?;
        Ok(recipe)
    }

    pub async fn free_memory(&self) -> Result<()> {
        // Block prompt submissions while cancelling jobs and clearing ComfyUI.
        let _submission = self.services.comfy_submission.lock().await;
        for job in self
            .jobs
            .lock()
            .unwrap()
            .values()
            .filter(|job| !job.finished())
        {
            job.cancel.cancel();
        }
        self.services.interrupt_and_free_comfy_memory().await
    }

    pub async fn generate(self: &Arc<Self>, recipe: Recipe, wait: bool) -> Result<Arc<Generation>> {
        let mut job = Generation::new();
        job.cancel = self.shutdown.child_token();
        let job = Arc::new(job);
        {
            let mut jobs = self.jobs.lock().unwrap();
            let excess = jobs.len().saturating_sub(100);
            let expired: Vec<_> = jobs
                .values()
                .take(excess)
                .filter(|job| job.finished())
                .map(|job| job.id.clone())
                .collect();
            for id in expired {
                jobs.shift_remove(&id);
            }
            ensure!(
                jobs.values().filter(|job| !job.finished()).count() < 16,
                "Generation queue is full"
            );
            jobs.insert(job.id.clone(), job.clone());
        }
        let manager = self.clone();
        let running = job.clone();
        tokio::spawn(async move {
            let result = manager.run(&running, &recipe).await;
            {
                let mut status = running.status.lock().unwrap();
                match result {
                    Ok(()) => status.state = "succeeded",
                    Err(error) => {
                        status.state = if error.is::<GenerationCancelled>() {
                            "cancelled"
                        } else {
                            "failed"
                        };
                        status.error = Some(error.to_string());
                        tracing::warn!(job = running.id, %error, "Generation did not complete");
                    }
                }
            }
            running.done.send_replace(true);
        });
        if wait {
            let guard = job.cancel.clone().drop_guard();
            job.wait().await;
            guard.disarm();
        }
        Ok(job)
    }

    async fn run(&self, job: &Generation, recipe: &Recipe) -> Result<()> {
        let services = &self.services;
        let _gpu = tokio::select! {
            biased;
            _ = job.cancel.cancelled() => anyhow::bail!(GenerationCancelled),
            guard = services.gpu.lock() => guard,
        };
        job.status.lock().unwrap().state = "preparing";
        services.recover().await?;
        ensure!(!job.cancel.is_cancelled(), GenerationCancelled);
        let baseline = services.prepare().await?;
        let result = self.render(job, recipe, baseline).await;
        job.status.lock().unwrap().state = "releasing";
        services.recover().await?;
        result
    }

    async fn render(&self, job: &Generation, recipe: &Recipe, baseline: Option<u64>) -> Result<()> {
        let services = &self.services;
        let settings = &services.settings;
        let spec = &settings.workflows[&recipe.workflow];
        let mut uploads = Vec::new();
        for id in &recipe.references {
            ensure!(!job.cancel.is_cancelled(), GenerationCancelled);
            let (_, data) = self.storage.image(id)?;
            uploads.push(services.upload(data).await?);
        }
        job.status.lock().unwrap().state = "running";
        let deadline = Instant::now() + settings.generation_timeout;
        for &seed in &recipe.seeds {
            ensure!(!job.cancel.is_cancelled(), GenerationCancelled);
            ensure!(Instant::now() < deadline, "Generation timed out");
            let graph = spec.render(
                &self.templates[&recipe.workflow],
                recipe,
                seed,
                &uploads,
                &settings.loras,
            )?;
            let (outputs, remote_id) = services
                .execute(graph, baseline, &job.cancel, deadline)
                .await?;
            let descriptors: Vec<_> = spec
                .output_nodes
                .iter()
                .filter_map(|node| outputs[node]["images"].as_array())
                .flatten()
                .collect();
            ensure!(
                !descriptors.is_empty(),
                "The configured output nodes returned no images"
            );
            for descriptor in descriptors {
                ensure!(!job.cancel.is_cancelled(), GenerationCancelled);
                let data = services.image(descriptor).await?;
                let storage = self.storage.clone();
                let metadata = json!({"workflow": recipe.workflow, "seed": seed, "generation_id": job.id,
                    "prompt_id": remote_id});
                let image =
                    tokio::task::spawn_blocking(move || storage.save(&data, metadata)).await??;
                job.status.lock().unwrap().images.push(image);
            }
        }
        Ok(())
    }
}
