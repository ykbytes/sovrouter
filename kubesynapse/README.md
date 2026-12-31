# KubeSynapse Autonomous Lab Configs (`SynapseGate v5`)

This directory contains the complete, sanitized KubeSynapse configuration used to run the **10-agent, 4-phase recursive SynapseGate v5 research & engineering lab** — exported directly from the cluster CRDs with **zero secrets, tokens, or internal cluster identifiers**.

## Directory Layout

| Path | Count | Contents |
| :--- | :---: | :--- |
| [`agents/`](agents/) | `10` | `AIAgent` CRDs (`ml-lead`, `ml-researcher`, `ml-data-engineer`, `ml-trainer`, `ml-gpu-experimenter`, `ml-rust-core`, `ml-rust-serving`, `ml-paper-author`, `ml-integrator`, `ml-reviewer`) |
| [`policies/`](policies/) | `4` | `AgentPolicy` least-privilege tool allowlists (`ml-research-lead-tools`, `ml-research-builder-tools`, `ml-research-integrator-tools`, `ml-research-reviewer-tools`) |
| [`skills/`](skills/) | `10` | Kubernetes `ConfigMap` manifests (`skills-synapsegate-*.yaml`) containing the full role-specific markdown skill packs (`orchestration-laws-r1-r9.md`, `colab-l4-execution-playbook.md`, `rust-core-crates-blueprint.md`, `independent-audit-checklist.md`, etc.) |
| [`workflows/`](workflows/) | `3` | `goal_definition_synapsegate_v5.json` (14 requirements, 4 phases, adversarial checks), `agentworkflow_synapsegate_v5.yaml` (CRD manifest), and `synapsegate-v5-recursive-lab.md` (shared lab contract) |

## Multi-Agent Topology

```mermaid
flowchart TD
    Lead["ml-lead<br/>(planner · ml-research-lead-tools)"]
    Lead --> Res["ml-researcher<br/>(arXiv + OpenRouter/HF catalog)"]
    Lead --> Data["ml-data-engineer<br/>(datasets, SPDX gate, Drain3 splits)"]
    Lead --> Tr["ml-trainer<br/>(QAT INT8 + long-ctx fusion)"]
    Lead --> GPU["ml-gpu-experimenter<br/>(live Colab L4 MCP training)"]
    Lead --> RCore["ml-rust-core<br/>(synapsegate-types/decision)"]
    Lead --> RServ["ml-rust-serving<br/>(synapsegate-pool/proxy/cli)"]
    Lead --> Paper["ml-paper-author<br/>(paper, docs, UI, MODEL_CARD)"]

    Res & Data & Tr & GPU & RCore & RServ & Paper --> Int["ml-integrator<br/>(only writer allowed to push GitHub)"]
    Int --> Rev["ml-reviewer<br/>(adversarial diff + compliance gate)"]
    Rev -->|FAIL w/ path/defect/fix| Lead
    Rev -->|PASS| Done["Phase Handoff / PR Candidate"]
```

## Policy Matrix (Least Privilege)

| `AgentPolicy` | Bound Agents | Key Allowed Capabilities |
| :--- | :--- | :--- |
| `ml-research-lead-tools` | `ml-lead` | Mission planning, workspace reads, read-only web/HF/GitHub inspection |
| `ml-research-builder-tools` | `ml-researcher`, `ml-data-engineer`, `ml-trainer`, `ml-gpu-experimenter`, `ml-rust-core`, `ml-rust-serving`, `ml-paper-author` | Workspace patch submission, read-only GitHub/HF/web, Colab MCP (no direct GitHub push) |
| `ml-research-integrator-tools` | `ml-integrator` | Workspace list/read/check + GitHub `push_files` / `get_commit` |
| `ml-research-reviewer-tools` | `ml-reviewer` | Independent workspace checks + GitHub `list_commits` / `get_commit` (no write/push) |

## Applying to a KubeSynapse Cluster

```bash
# Replace namespace `kubesynapse-lab` with your target namespace if needed.
kubectl apply -f kubesynapse/policies/
kubectl apply -f kubesynapse/skills/skills-synapsegate-*.yaml
kubectl apply -f kubesynapse/agents/
kubectl apply -f kubesynapse/workflows/agentworkflow_synapsegate_v5.yaml
```

> **Security Note:** All exported manifests are sanitized (no PATs, HF tokens, Colab proxy tokens, bearer tokens, or internal cluster names). Configure provider secrets, GitHub MCP credentials, Hugging Face MCP credentials, and optional Colab MCP endpoints separately inside your cluster's secret store before launching a run.
