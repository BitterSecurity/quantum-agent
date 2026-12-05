//! `draw_mermaid_png` through Mermaid.INK (network): run with
//! `LG_MERMAID_INK=1 cargo test --features mermaid-png --test draw_png`; `LG_PNG_OUT=<path>` keeps
//! the image (compared byte for byte with upstream's in `facade/draw_check.py --png`).
#![cfg(feature = "mermaid-png")]

use quantum_agent::draw::{DrawEdge, DrawGraph, DrawNode, MermaidOpts, MermaidPngOpts, mermaid_ink_url};

fn graph() -> DrawGraph {
    let mut g = DrawGraph::default();
    for id in ["__start__", "a", "__end__"] {
        g.nodes.insert(id.into(), DrawNode { id: id.into(), name: id.into(), metadata: None });
    }
    for (s, t) in [("__start__", "a"), ("a", "__end__")] {
        g.edges.push(DrawEdge { source: s.into(), target: t.into(), data: None, conditional: false });
    }
    g
}

#[test]
fn url_matches_upstream_form() {
    // `_render_mermaid_using_api`: base64 of the syntax, `!` before a named color, quoted
    let u = mermaid_ink_url("graph TD;\n", None, Some("white"), "png");
    assert_eq!(u, "https://mermaid.ink/img/Z3JhcGggVEQ7Cg==?type=png&bgColor=%21white");
    assert!(mermaid_ink_url("x", Some("http://h"), Some("#fff"), "png").ends_with("bgColor=%23fff"));
}

#[tokio::test]
async fn png_from_mermaid_ink() {
    if std::env::var("LG_MERMAID_INK").as_deref() != Ok("1") {
        eprintln!("skipped: set LG_MERMAID_INK=1 (needs https://mermaid.ink)");
        return;
    }
    let out = std::env::var("LG_PNG_OUT").ok().map(std::path::PathBuf::from);
    let png = graph()
        .draw_mermaid_png(&MermaidOpts::default(), &MermaidPngOpts { output_file_path: out, ..Default::default() })
        .await
        .expect("png");
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
}

/// `draw_method=PYPPETEER`: a headless Chromium renders the drawing locally; the image is the
/// drawing plus `padding`, at `device_scale_factor` (skipped without a browser).
#[test]
fn png_rendered_locally() {
    use quantum_agent::draw::MermaidLocalOpts;
    let g = graph();
    let size = |png: &[u8]| (u32::from_be_bytes(png[16..20].try_into().unwrap()), u32::from_be_bytes(png[20..24].try_into().unwrap()));
    let a = match g.draw_mermaid_png_local(&MermaidOpts::default(), &MermaidLocalOpts::default()) {
        Ok(png) => png,
        Err(e) => {
            assert_eq!(e.kind(), "ImportError", "{e:?}");
            eprintln!("skipped: no Chromium");
            return;
        }
    };
    assert_eq!(&a[..8], b"\x89PNG\r\n\x1a\n");
    let b = g.draw_mermaid_png_local(&MermaidOpts::default(), &MermaidLocalOpts { padding: 50, ..Default::default() }).unwrap();
    let ((wa, ha), (wb, hb)) = (size(&a), size(&b));
    assert_eq!(wa % 3, 0, "device scale factor 3");
    // 40 more CSS pixels of padding, times the scale factor
    assert_eq!((wb - wa, hb - ha), (120, 120));
}
