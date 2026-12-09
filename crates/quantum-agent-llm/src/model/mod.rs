//! Provider-independent model data: which wire a request speaks, how a configured model name
//! relates to the vendor's own name, what a model supports, what a call used and cost, and how a
//! failed call is classified. Always compiled and free of HTTP, so a gateway adapter, a wire
//! client and the harness all read the same types.

pub mod error;
pub mod info;
pub mod model_ref;
pub mod reasoning;
pub mod served;
pub mod settings;
pub mod usage;
pub mod wire;

pub use error::{Delivery, ErrorClass, LlmError, is_image_input_error};
pub use info::{Catalog, ModelInfo, Supports};
pub use model_ref::{ModelRef, Vendor, base_model, claude_name};
pub use reasoning::{rejects_reasoning, strip_reasoning};
pub use served::Served;
pub use settings::{ApiKey, KeyError, Streaming};
pub use usage::{Cost, CostPolicy, CostSource, Usage, UsageTotals};
pub use wire::{Wire, WireSet};
