use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeckVisionError {
    pub error: String,
    pub message: String,
    #[serde(default = "default_details")]
    pub details: Value,
}

fn default_details() -> Value {
    Value::Object(serde_json::Map::new())
}

impl DeckVisionError {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            error: code.into(),
            message: message.into(),
            details: default_details(),
        }
    }

    pub fn with_details(
        code: impl Into<String>,
        message: impl Into<String>,
        details: Value,
    ) -> Self {
        Self {
            error: code.into(),
            message: message.into(),
            details,
        }
    }

    pub fn code(&self) -> &str {
        &self.error
    }

    pub fn http_status(&self) -> u16 {
        match self.error.as_str() {
            "upload_too_large" => 413,
            "empty_upload" | "image_not_found" | "image_read_failed" | "upload_read_failed" => 400,
            "asset_cache_invalid" | "asset_fetch_failed" | "asset_cache_not_ready" => 503,
            "internal_server_error" => 500,
            _ => 422,
        }
    }
}

impl fmt::Display for DeckVisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.error, self.message)
    }
}

impl std::error::Error for DeckVisionError {}
