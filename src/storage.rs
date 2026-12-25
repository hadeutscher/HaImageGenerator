use crate::config::{Settings, identifier};
use anyhow::{Context, Result, ensure};
use image::{GenericImageView, ImageFormat, ImageReader};
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};
use std::{
    fs,
    io::{Cursor, Write},
    path::PathBuf,
};
use time::{OffsetDateTime, format_description::well_known::Rfc3339};
use uuid::Uuid;

#[derive(Clone, Copy)]
pub enum Table {
    Images,
    Characters,
}

impl Table {
    fn name(self) -> &'static str {
        match self {
            Self::Images => "images",
            Self::Characters => "characters",
        }
    }
}

#[derive(Clone)]
pub struct Storage {
    output: PathBuf,
    database: PathBuf,
    pub max_bytes: usize,
    max_pixels: u64,
}

impl Storage {
    pub fn new(settings: &Settings) -> Result<Self> {
        let output = settings
            .output_directory
            .clone()
            .unwrap_or_else(|| settings.storage.join("images"));
        fs::create_dir_all(&settings.storage)?;
        fs::create_dir_all(&output)?;
        let storage = Self {
            output,
            database: settings.storage.join("metadata.sqlite3"),
            max_bytes: settings.max_image_bytes,
            max_pixels: settings.max_image_pixels,
        };
        storage.connect()?.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS images (id TEXT PRIMARY KEY, record TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS characters (id TEXT PRIMARY KEY, record TEXT NOT NULL);
        ",
        )?;
        Ok(storage)
    }

    fn connect(&self) -> Result<Connection> {
        Ok(Connection::open(&self.database)?)
    }

    pub fn save(&self, data: &[u8], mut record: Value) -> Result<Value> {
        ensure!(
            data.len() <= self.max_bytes,
            "Image exceeds the configured size limit"
        );
        let format = image::guess_format(data)?;
        ensure!(
            matches!(
                format,
                ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP
            ),
            "Unsupported image format"
        );
        let reader = || ImageReader::with_format(Cursor::new(data), format);
        let (width, height) = reader().into_dimensions()?;
        ensure!(
            u64::from(width) * u64::from(height) <= self.max_pixels,
            "Image exceeds the configured pixel limit"
        );
        let image = reader().decode()?;
        let mut png = Cursor::new(Vec::new());
        let image = if image.color().has_alpha() {
            image.to_rgba8().into()
        } else {
            image.to_rgb8().into()
        };
        let image: image::DynamicImage = image;
        debug_assert_eq!(image.dimensions(), (width, height));
        image.write_to(&mut png, ImageFormat::Png)?;
        ensure!(
            png.get_ref().len() <= self.max_bytes,
            "Normalized PNG exceeds the configured size limit"
        );
        let id = Uuid::new_v4().simple().to_string();
        record["id"] = json!(id);
        record["width"] = json!(width);
        record["height"] = json!(height);
        record["created_at"] = json!(OffsetDateTime::now_utc().format(&Rfc3339)?);
        let path = self.output.join(format!("{id}.png"));
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        let result = (|| -> Result<()> {
            file.write_all(png.get_ref())?;
            drop(file);
            self.connect()?.execute(
                "INSERT INTO images VALUES (?1, ?2)",
                params![id, record.to_string()],
            )?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(path);
        }
        result?;
        Ok(record)
    }

    pub fn get(&self, table: Table, id: &str) -> Result<Value> {
        ensure!(identifier(id), "Invalid identifier");
        let query = format!("SELECT record FROM {} WHERE id = ?1", table.name());
        let row: String = self
            .connect()?
            .query_row(&query, [id], |row| row.get(0))
            .optional()?
            .with_context(|| format!("Unknown ID: {id}"))?;
        Ok(serde_json::from_str(&row)?)
    }

    pub fn image(&self, id: &str) -> Result<(Value, Vec<u8>)> {
        let record = self.get(Table::Images, id)?;
        let data = fs::read(self.output.join(format!("{id}.png")))?;
        ensure!(
            data.len() <= self.max_bytes,
            "Stored image exceeds the configured size limit"
        );
        Ok((record, data))
    }

    pub fn list(&self, table: Table, limit: u32, offset: u32) -> Result<Vec<Value>> {
        ensure!(
            (1..=100).contains(&limit),
            "Limit must be between 1 and 100"
        );
        let connection = self.connect()?;
        let mut statement = connection.prepare(&format!(
            "SELECT record FROM {} ORDER BY rowid DESC LIMIT ?1 OFFSET ?2",
            table.name()
        ))?;
        let rows = statement.query_map(params![limit, offset], |row| row.get::<_, String>(0))?;
        rows.map(|row| Ok(serde_json::from_str(&row?)?)).collect()
    }

    pub fn character(&self, id: &str, record: &Value, create: bool) -> Result<()> {
        ensure!(identifier(id), "Invalid character ID");
        for reference in record["reference_images"]
            .as_array()
            .context("Expected reference IDs")?
        {
            self.get(
                Table::Images,
                reference.as_str().context("Expected a reference ID")?,
            )?;
        }
        let db = self.connect()?;
        let query = if create {
            "INSERT OR IGNORE INTO characters VALUES (?1, ?2)"
        } else {
            "UPDATE characters SET record = ?2 WHERE id = ?1"
        };
        let changed = db.execute(query, params![id, record.to_string()])?;
        ensure!(
            changed == 1,
            "{}",
            if create {
                "Character ID already exists"
            } else {
                "Unknown character ID"
            }
        );
        Ok(())
    }

    pub fn delete_character(&self, id: &str) -> Result<bool> {
        ensure!(identifier(id), "Invalid character ID");
        Ok(self
            .connect()?
            .execute("DELETE FROM characters WHERE id = ?1", [id])?
            != 0)
    }
}
