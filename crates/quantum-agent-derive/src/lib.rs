//! `#[derive(State)]`: a typed state schema for `quantum_agent::typed`.
//!
//! ```ignore
//! #[derive(State, Clone, Debug, Default, Serialize, Deserialize)]
//! struct Agent {
//!     #[state(reducer = "messages")]
//!     messages: Vec<Value>,
//!     #[state(reducer = "add")]
//!     steps: Vec<String>,
//!     answer: Option<String>,              // last value (default)
//!     #[state(reducer_fn = "merge")]       // fn(&CVal, &CVal) -> Result<CVal, Fail>
//!     notes: Value,
//!     #[state(managed = "remaining_steps")]
//!     remaining: i64,
//! }
//! ```
//!
//! Generates `impl State for Agent` (the schema, reading and writing values) and `AgentUpdate`:
//! the same fields as `Option`s, a node's partial update (`Into<NodeOut>`).

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{Data, DeriveInput, Fields, LitStr, parse_macro_input};

#[proc_macro_derive(State, attributes(state))]
pub fn derive_state(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match expand(input) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

struct FieldSpec {
    ident: syn::Ident,
    ty: syn::Type,
    key: proc_macro2::TokenStream,
    managed: bool,
}

fn expand(input: DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let name = &input.ident;
    let vis = &input.vis;
    let update = format_ident!("{}Update", name);
    let Data::Struct(data) = &input.data else {
        return Err(syn::Error::new_spanned(&input, "State derives on structs"));
    };
    let Fields::Named(named) = &data.fields else {
        return Err(syn::Error::new_spanned(&input, "State needs named fields"));
    };
    let mut fields = Vec::new();
    for f in &named.named {
        let ident = f.ident.clone().expect("named");
        let mut reducer: Option<String> = None;
        let mut reducer_fn: Option<syn::Path> = None;
        let mut managed: Option<String> = None;
        for attr in &f.attrs {
            if !attr.path().is_ident("state") {
                continue;
            }
            attr.parse_nested_meta(|m| {
                let v: LitStr = m.value()?.parse()?;
                if m.path.is_ident("reducer") {
                    reducer = Some(v.value());
                } else if m.path.is_ident("reducer_fn") {
                    reducer_fn = Some(v.parse()?);
                } else if m.path.is_ident("managed") {
                    managed = Some(v.value());
                } else {
                    return Err(m.error("expected `reducer`, `reducer_fn` or `managed`"));
                }
                Ok(())
            })?;
        }
        let key = if let Some(m) = &managed {
            match m.as_str() {
                "remaining_steps" => quote!(::quantum_agent::graph::StateKey::from(::quantum_agent::managed::Managed::RemainingSteps)),
                "is_last_step" => quote!(::quantum_agent::graph::StateKey::from(::quantum_agent::managed::Managed::IsLastStep)),
                other => return Err(syn::Error::new_spanned(&ident, format!("unknown managed value `{other}`"))),
            }
        } else if let Some(p) = &reducer_fn {
            quote!(::quantum_agent::graph::StateKey::from(::quantum_agent::channels::Channel::binop(::std::sync::Arc::new(#p), None)))
        } else {
            let ch = match reducer.as_deref().unwrap_or("last") {
                "last" => quote!(::quantum_agent::channels::Channel::LastValue),
                "add" => quote!(::quantum_agent::channels::Channel::list_add()),
                "messages" => quote!(::quantum_agent::channels::Channel::messages()),
                "sum" => quote!(::quantum_agent::channels::Channel::py_add(Some(::serde_json::json!(0)))),
                "any" => quote!(::quantum_agent::channels::Channel::AnyValue),
                "ephemeral" => quote!(::quantum_agent::channels::Channel::Ephemeral { guard: true }),
                "untracked" => quote!(::quantum_agent::channels::Channel::Untracked { guard: true }),
                "topic" => quote!(::quantum_agent::channels::Channel::Topic { accumulate: false }),
                "last_after_finish" => quote!(::quantum_agent::channels::Channel::LastValueAfterFinish),
                other => return Err(syn::Error::new_spanned(&ident, format!("unknown reducer `{other}`"))),
            };
            quote!(::quantum_agent::graph::StateKey::from(#ch))
        };
        fields.push(FieldSpec { ident, ty: f.ty.clone(), key, managed: managed.is_some() });
    }
    let schema = fields.iter().map(|f| {
        // a raw identifier (`r#final`) names the channel `final`
        let n = f.ident.to_string().trim_start_matches("r#").to_string();
        let k = &f.key;
        quote!((#n, #k))
    });
    let upd_fields = fields.iter().filter(|f| !f.managed).map(|f| {
        let (i, t) = (&f.ident, &f.ty);
        quote!(#[serde(skip_serializing_if = "Option::is_none")] pub #i: Option<#t>)
    });
    Ok(quote! {
        impl ::quantum_agent::typed::State for #name {
            type Update = #update;
            fn schema() -> Vec<(&'static str, ::quantum_agent::graph::StateKey)> {
                vec![#(#schema),*]
            }
        }

        /// A partial update of the state: the fields set are written.
        #[derive(Clone, Debug, Default, ::serde::Serialize)]
        #vis struct #update {
            #(#upd_fields),*
        }

        impl From<#update> for ::quantum_agent::graph::NodeOut {
            fn from(u: #update) -> Self {
                ::quantum_agent::typed::update_of(&u)
            }
        }
    })
}
