use anyhow::{Context, Result, anyhow, ensure};
use indexmap::IndexMap;
use regex::Regex;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

pub fn config_path(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(path) = explicit {
        return Ok(path);
    }
    let directory = dirs::config_dir()
        .context("Could not locate the OS config directory. Pass --config with a file path.")?
        .join("HaImage");
    let path = directory.join("config.json");
    if !path.try_exists()? {
        fs::create_dir_all(&directory)?;
        let mut config = tempfile::NamedTempFile::new_in(directory)?;
        std::io::Write::write_all(&mut config, b"{}\n")?;
        match config.persist_noclobber(&path) {
            Ok(_) => {}
            Err(error) if error.error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => {
                return Err(error.error).with_context(|| {
                    format!("Could not create default config {}", path.display())
                });
            }
        }
    }
    Ok(path)
}

pub fn identifier(id: &str) -> bool {
    let bytes = id.as_bytes();
    let alphanumeric = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    !bytes.is_empty()
        && bytes.len() <= 64
        && alphanumeric(bytes[0])
        && bytes
            .iter()
            .all(|&b| alphanumeric(b) || b == b'_' || b == b'-')
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
pub struct Adapter {
    pub id: String,
    pub strength: Option<f64>,
    pub clip_strength: Option<f64>,
}

fn strength() -> f64 {
    1.0
}

#[derive(Deserialize, Serialize)]
pub struct Lora {
    pub filename: String,
    pub model_family: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "strength")]
    default_strength: f64,
    clip_strength: Option<f64>,
    #[serde(default)]
    trigger_words: Vec<String>,
}

#[derive(Deserialize)]
struct Slot {
    node: String,
    key: String,
}

impl Slot {
    fn get<'a>(&self, graph: &'a Value) -> Result<&'a Value> {
        graph
            .get(&self.node)
            .and_then(|node| node.get("inputs"))
            .and_then(|inputs| inputs.get(&self.key))
            .with_context(|| format!("Invalid node mapping {}.{}", self.node, self.key))
    }
    fn set(&self, graph: &mut Value, value: Value) -> Result<()> {
        self.get(graph)?;
        graph[&self.node]["inputs"][&self.key] = value;
        Ok(())
    }
}

#[derive(Deserialize)]
pub struct Workflow {
    path: PathBuf,
    pub model_family: String,
    pub capability: String,
    #[serde(default)]
    description: String,
    prompt: Slot,
    seed: Slot,
    width: Option<Slot>,
    height: Option<Slot>,
    #[serde(default)]
    references: Vec<Slot>,
    pub output_nodes: Vec<String>,
    model: Option<Slot>,
    clip: Option<Slot>,
    #[serde(default)]
    defaults: Vec<(Slot, Value)>,
    #[serde(default)]
    pub loras: Vec<Adapter>,
    #[serde(default)]
    trigger_words: Vec<String>,
}

pub struct Recipe {
    pub workflow: String,
    pub prompt: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub adapters: IndexMap<String, Adapter>,
    pub seeds: Vec<u64>,
    pub references: Vec<String>,
}

impl Workflow {
    fn load(&self, base: &Path) -> Result<Value> {
        let path = base.join(&self.path);
        let graph: Value = serde_json::from_slice(
            &fs::read(&path)
                .with_context(|| format!("Could not read workflow {}", path.display()))?,
        )?;
        ensure!(
            graph.as_object().is_some_and(|nodes| nodes
                .values()
                .all(|node| node["class_type"].is_string() && node["inputs"].is_object())),
            "Workflow must be an API-format ComfyUI graph"
        );
        let slots = [&self.prompt, &self.seed]
            .into_iter()
            .chain(
                [&self.width, &self.height, &self.model, &self.clip]
                    .into_iter()
                    .flatten(),
            )
            .chain(&self.references)
            .chain(self.defaults.iter().map(|(slot, _)| slot));
        for slot in slots {
            slot.get(&graph)?;
        }
        ensure!(
            !self.output_nodes.is_empty()
                && self.output_nodes.iter().all(|id| graph.get(id).is_some()),
            "Invalid workflow output nodes"
        );
        ensure!(
            matches!(self.capability.as_str(), "generate" | "edit"),
            "Invalid workflow capability"
        );
        ensure!(
            self.capability != "edit" || !self.references.is_empty(),
            "Edit workflow needs reference mappings"
        );
        for slot in [&self.model, &self.clip].into_iter().flatten() {
            let link = slot
                .get(&graph)?
                .as_array()
                .context("LoRA insertion requires a graph connection")?;
            ensure!(
                link.len() == 2
                    && link[0].as_str().is_some_and(|id| graph.get(id).is_some())
                    && link[1].as_u64().is_some(),
                "LoRA insertion requires a graph connection"
            );
        }
        Ok(graph)
    }

    pub fn describe(&self) -> Value {
        json!({"capability": self.capability, "description": self.description, "model_family": self.model_family,
            "reference_slots": self.references.len(), "supports_width": self.width.is_some(),
            "supports_height": self.height.is_some()})
    }

    pub fn validate_references(&self, count: usize, edit: bool) -> Result<()> {
        ensure!(
            !(edit || count > 0) || (count > 0 && self.capability == "edit"),
            "Image editing requires references and an edit workflow"
        );
        ensure!(
            self.capability != "edit" || count > 0,
            "The selected workflow requires reference images"
        );
        ensure!(
            count <= self.references.len(),
            "The selected workflow supports at most {} references",
            self.references.len()
        );
        Ok(())
    }

    pub fn render(
        &self,
        template: &Value,
        recipe: &Recipe,
        seed: u64,
        uploads: &[String],
        loras: &BTreeMap<String, Lora>,
    ) -> Result<Value> {
        let mut graph = template.clone();
        for (slot, value) in &self.defaults {
            slot.set(&mut graph, value.clone())?;
        }
        let mut words: Vec<&str> = self.trigger_words.iter().map(String::as_str).collect();
        for (index, (id, adapter)) in recipe.adapters.iter().enumerate() {
            let lora = loras
                .get(id)
                .with_context(|| format!("Unknown LoRA {id}"))?;
            let model = self
                .model
                .as_ref()
                .filter(|_| lora.model_family == self.model_family)
                .with_context(|| format!("LoRA {id} is incompatible with this workflow"))?;
            let clip = adapter
                .clip_strength
                .or(lora.clip_strength)
                .unwrap_or_default();
            let strength = adapter.strength.unwrap_or(lora.default_strength);
            ensure!(
                (-4.0..=4.0).contains(&strength) && (-4.0..=4.0).contains(&clip),
                "Invalid LoRA strength"
            );
            let node = format!("haimage_lora_{index}");
            ensure!(
                graph.get(&node).is_none(),
                "Workflow uses a reserved LoRA node ID"
            );
            let mut inputs = json!({"model": model.get(&graph)?, "lora_name": lora.filename,
                "strength_model": strength});
            let class = if clip != 0.0 {
                let slot = self
                    .clip
                    .as_ref()
                    .context("This workflow only supports model-only LoRAs")?;
                inputs["clip"] = slot.get(&graph)?.clone();
                inputs["strength_clip"] = json!(clip);
                slot.set(&mut graph, json!([node, 1]))?;
                "LoraLoader"
            } else {
                "LoraLoaderModelOnly"
            };
            graph[&node] = json!({"class_type": class, "inputs": inputs});
            model.set(&mut graph, json!([node, 0]))?;
            words.extend(lora.trigger_words.iter().map(String::as_str));
        }
        let mut seen = HashSet::new();
        let mut prompt = String::new();
        for word in words {
            let pattern = format!(r"(?i)(?:^|\W){}(?:\W|$)", regex::escape(word));
            if seen.insert(word) && !Regex::new(&pattern)?.is_match(&recipe.prompt) {
                prompt.push_str(word);
                prompt.push(' ');
            }
        }
        prompt.push_str(&recipe.prompt);
        self.prompt.set(&mut graph, json!(prompt))?;
        self.seed.set(&mut graph, json!(seed))?;
        for (slot, dimension) in [(&self.width, recipe.width), (&self.height, recipe.height)] {
            if let Some(dimension) = dimension {
                ensure!(
                    (64..=2048).contains(&dimension) && dimension % 8 == 0,
                    "Invalid image dimensions"
                );
                slot.as_ref()
                    .context("The workflow does not support the requested dimensions")?
                    .set(&mut graph, json!(dimension))?;
            }
        }
        if let Some(first) = uploads.first() {
            for (index, slot) in self.references.iter().enumerate() {
                slot.set(&mut graph, json!(uploads.get(index).unwrap_or(first)))?;
            }
        }
        Ok(graph)
    }
}

#[derive(Deserialize)]
#[serde(default)]
pub struct Settings {
    #[serde(deserialize_with = "service_url")]
    pub ollama_url: reqwest::Url,
    #[serde(deserialize_with = "service_url")]
    pub comfy_url: reqwest::Url,
    pub storage: PathBuf,
    pub output_directory: Option<PathBuf>,
    pub workflows: BTreeMap<String, Workflow>,
    pub loras: BTreeMap<String, Lora>,
    pub default_generate: Option<String>,
    pub default_edit: Option<String>,
    #[serde(deserialize_with = "duration")]
    pub request_timeout: Duration,
    #[serde(deserialize_with = "duration")]
    pub generation_timeout: Duration,
    #[serde(deserialize_with = "duration")]
    pub inference_timeout: Duration,
    #[serde(deserialize_with = "duration")]
    pub recovery_timeout: Duration,
    pub retries: u32,
    #[serde(deserialize_with = "duration")]
    pub poll_interval: Duration,
    pub gpu_index: Option<u32>,
    pub unload_models: bool,
    pub minimum_free_mib: u64,
    pub release_tolerance_mib: u64,
    pub verify_gpu: bool,
    pub max_image_bytes: usize,
    pub max_image_pixels: u64,
}

fn service_url<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<reqwest::Url, D::Error> {
    String::deserialize(deserializer)?
        .parse()
        .map_err(serde::de::Error::custom)
}

fn duration<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Duration, D::Error> {
    let seconds = f64::deserialize(deserializer)?;
    Duration::try_from_secs_f64(seconds)
        .ok()
        .filter(|value| !value.is_zero())
        .ok_or_else(|| serde::de::Error::custom("Expected a positive duration in seconds"))
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            ollama_url: "http://127.0.0.1:11434".parse().unwrap(),
            comfy_url: "http://127.0.0.1:8188".parse().unwrap(),
            storage: "data".into(),
            output_directory: None,
            workflows: BTreeMap::new(),
            loras: BTreeMap::new(),
            default_generate: None,
            default_edit: None,
            request_timeout: Duration::from_secs(15),
            generation_timeout: Duration::from_secs(600),
            inference_timeout: Duration::from_secs(300),
            recovery_timeout: Duration::from_secs(120),
            retries: 2,
            poll_interval: Duration::from_millis(500),
            gpu_index: None,
            unload_models: true,
            minimum_free_mib: 6144,
            release_tolerance_mib: 384,
            verify_gpu: true,
            max_image_bytes: 20 * 1024 * 1024,
            max_image_pixels: 4096 * 4096,
        }
    }
}

impl Settings {
    pub fn read(path: &Path) -> Result<Self> {
        let base = path.parent().unwrap_or(Path::new("."));
        let mut settings: Self = serde_json::from_slice(
            &fs::read(path).with_context(|| format!("Could not read {}", path.display()))?,
        )?;
        settings.storage = base.join(settings.storage);
        settings.output_directory = settings.output_directory.map(|path| base.join(path));
        for url in [&settings.comfy_url, &settings.ollama_url] {
            ensure!(
                matches!(url.scheme(), "http" | "https") && url.host().is_some(),
                "Expected an HTTP service URL"
            );
        }
        ensure!(
            settings.retries <= 5 && settings.max_image_bytes > 0 && settings.max_image_pixels > 0,
            "Invalid retry or image size limits"
        );
        ensure!(
            settings
                .workflows
                .keys()
                .chain(settings.loras.keys())
                .all(|id| identifier(id)),
            "Invalid registry identifier"
        );
        for (capability, name) in [
            ("generate", &settings.default_generate),
            ("edit", &settings.default_edit),
        ] {
            if let Some(name) = name {
                ensure!(
                    settings
                        .workflows
                        .get(name)
                        .is_some_and(|entry| entry.capability == capability),
                    "Invalid default {capability} workflow"
                );
            }
        }
        Ok(settings)
    }

    pub fn load_workflows(&self, base: &Path) -> Result<BTreeMap<String, Value>> {
        self.workflows
            .iter()
            .map(|(id, spec)| {
                let template = spec
                    .load(base)
                    .with_context(|| format!("Invalid workflow {id}"))?;
                let recipe = Recipe {
                    workflow: id.clone(),
                    prompt: String::new(),
                    width: None,
                    height: None,
                    adapters: spec
                        .loras
                        .iter()
                        .map(|adapter| (adapter.id.clone(), adapter.clone()))
                        .collect(),
                    seeds: vec![],
                    references: vec![],
                };
                spec.render(&template, &recipe, 0, &[], &self.loras)
                    .map_err(|error| anyhow!("Invalid workflow {id}: {error}"))?;
                Ok((id.clone(), template))
            })
            .collect()
    }
}
