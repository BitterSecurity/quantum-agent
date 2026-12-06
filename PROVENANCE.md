# Source provenance

Quantum Agent is a separate Rust agent runtime framework. Parts of its source
derive from MIT-licensed work maintained by LangChain, Inc. The following
package versions were used during development. They identify source lineage,
not complete compatibility or a Quantum Agent release version.

| Reference package | Reference version |
| --- | --- |
| langgraph | 1.2.24 |
| langgraph-prebuilt | 1.1.3 |
| langgraph-checkpoint | 4.3.2 |
| langgraph-checkpoint-sqlite | 3.1.3 |
| langgraph-checkpoint-postgres | 3.2.1 |
| langgraph-checkpoint-conformance | 0.0.2 |
| langgraph-sdk | 0.4.14 |

The [LangGraph source](https://github.com/langchain-ai/langgraph) is distributed
under the MIT License. This repository retains the applicable LangChain
copyright notice and license terms in [LICENSE](LICENSE) and [NOTICE](NOTICE).
The API server and CLI are part of this release. The API crate implements the
HTTP interface independently. Its generated request schemas and captured
response fixtures are distributed under Elastic-2.0, as recorded in the
[API NOTICE](crates/quantum-agent-api/NOTICE). Modified A2UI JSON assets are
distributed under Apache-2.0 and documented beside those files.
