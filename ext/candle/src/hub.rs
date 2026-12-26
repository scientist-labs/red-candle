//! Keep Hub configuration consistent for blocking and async model loaders.

use hf_hub::api::{sync, tokio};

pub(crate) fn sync_api() -> Result<sync::Api, sync::ApiError> {
    sync::ApiBuilder::from_env().build()
}

pub(crate) fn async_api() -> Result<tokio::Api, tokio::ApiError> {
    tokio::ApiBuilder::from_env().build()
}
