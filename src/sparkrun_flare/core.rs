// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2026 Spark Arena contributors
// SPDX-License-Identifier: Apache-2.0

//! CPU-only signed metadata planning for independently acquired rank-local cores.
use flare_helios::{
    core::{
        protection::{self, Selection},
        reader::{self, Metadata},
    },
    runtime_core::{Publisher, VerifiedCore},
};
use serde_json::{Value, json};
use std::{collections::BTreeSet, fs, path::Path};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[cfg(test)]
fn plan(primary: &Path, profiles: &[Publisher], tp: u32, rank: u32) -> Result<Value> {
    plan_deployment(primary, profiles, tp, rank, None)
}

fn plan_deployment(primary: &Path, profiles: &[Publisher], tp: u32, rank: u32, deployment_id: Option<&str>) -> Result<Value> {
    if tp == 0 || rank >= tp {
        return Err("rank must be within the selected TP size".into());
    }
    let metadata = Metadata::open(primary)?;
    let catalog = protection::verify_metadata(&metadata, profiles, Selection::Catalog)?;
    let mut matches = Vec::new();
    let mut tensor_parallel_sizes = BTreeSet::new();
    for index in 0..catalog.core().deployments.len() {
        let body = catalog.deployment_body(index)?;
        let size = body.tensor_parallel;
        tensor_parallel_sizes.insert(size);
        if size == tp && deployment_id.is_none_or(|id| body.deployment_id == id) {
            matches.push(index);
        }
    }
    if matches.len() != 1 {
        return Err("SPARKRUN_FLARE_UNAVAILABLE core must have exactly one deployment matching the requested TP size and deployment ID; set flare.download.deployment to disambiguate".into());
    }
    let deployment = catalog.deployment_body(matches[0])?;
    let selected_id = deployment.deployment_id.clone();
    let architecture = deployment.architecture;
    let contract = deployment.contract;
    let verified = catalog.into_deployment(matches[0], Some(rank))?;
    // Match native deployment selection: an omitted/zero shared ceiling is
    // supplied by the authenticated rank execution, rather than recipe hints.
    let max_active = contract.as_ref().and_then(|value| value.max_active)
        .filter(|value| *value > 0)
        .unwrap_or_else(|| verified.rank(rank).and_then(|body| body.execution.as_ref())
            .map_or(1, |execution| execution.max_active.max(1)));
    let required = reader::required_payloads(&verified)?;
    let mut files = BTreeSet::new();
    for id in required {
        let location = metadata
            .locations
            .locations
            .iter()
            .find(|entry| entry.payload_id == id)
            .ok_or("selected rank has no payload location")?;
        if !location.file.is_empty() {
            files.insert(location.file.clone());
        }
    }
    Ok(json!({"deployment": selected_id, "rank": rank, "tensor_parallel": tp, "tensor_parallel_sizes": tensor_parallel_sizes, "files": files, "architecture": architecture,
        "contract": contract.map(|value| json!({"max_sequence_tokens": value.max_sequence_tokens,
            "prefill_chunk_size": value.prefill_chunk_size, "max_active": max_active,
            "pages": value.pages, "page_tokens": value.page_tokens})),
        "core_id": verified.core_id().iter().map(|b| format!("{b:02x}")).collect::<String>(),
        "envelope_sha256": verified.envelope_digest().iter().map(|b| format!("{b:02x}")).collect::<String>(),
        "publisher": verified.publisher(), "hardware": verified.core().hardware_identity,
        "official_source": verified.core().publisher.as_ref().map(|publisher| publisher.official_source.clone()),
        "license": verified.core().publisher.as_ref().map(|publisher| json!({"name": publisher.license_name, "link": publisher.license_link}))}))
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let expected = if args.get(1).is_some_and(|operation| operation == "accept") {
        7
    } else {
        6
    };
    if args.len() < expected {
        return Err(
            "usage: sparkrun-flare-core plan|verify|accept PRIMARY PROFILE TP RANK [TRUST_STORE] [--deployment ID]"
                .into(),
        );
    }
    let deployment = match &args[expected..] {
        [] => None,
        [flag, id] if flag == "--deployment" && !id.is_empty() => Some(id.as_str()),
        _ => return Err("expected optional --deployment ID after the operation arguments".into()),
    };
    let profiles: Vec<Publisher> = serde_json::from_slice(&fs::read(&args[3])?)?;
    let tp: u32 = args[4].parse()?;
    let rank: u32 = args[5].parse()?;
    let value = plan_deployment(Path::new(&args[2]), &profiles, tp, rank, deployment)?;
    match args[1].as_str() {
        "plan" => {}
        "verify" => {
            let core = if let Some(id) = deployment {
                VerifiedCore::open_deployment_id(Path::new(&args[2]), &profiles, id, if tp > 1 { Some(rank) } else { None })?
            } else { VerifiedCore::open_tensor_parallel(
                Path::new(&args[2]),
                &profiles,
                tp,
                if tp > 1 { Some(rank) } else { None },
            )? };
            core.verify_stored_data()?;
        }
        "accept" => {
            let review = flare::trust::review(
                Path::new(&args[2]),
                &flare::trust::ReviewOptions {
                    publisher_keys: vec![args[3].clone().into()],
                    deployment_id: deployment.map(str::to_owned),
                    hub: flare::options::HubOptions {
                        offline: true,
                        ..Default::default()
                    },
                    trust_store: Some(args[6].clone().into()),
                    rank: if tp > 1 { Some(rank as usize) } else { None },
                    tensor_parallel: Some(tp),
                    ..Default::default()
                },
            )?;
            let acceptance = flare::trust::Acceptance {
                fingerprint: review.disclosure.fingerprint.clone(),
                namespace: review.disclosure.namespace.clone(),
            };
            review.accept(&acceptance, false, true, None)?;
        }
        _ => return Err("operation must be plan, verify, or accept".into()),
    }
    println!("{}", serde_json::to_string(&value)?);
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flare_helios::core::{PayloadId, container, export, schema::wire};
    use ring::signature::{Ed25519KeyPair, KeyPair};
    use std::sync::Arc;

    fn fixture(parent: &Path) -> (std::path::PathBuf, Publisher) {
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        fixture_with(parent, 2, 1, &key)
    }

    fn fixture_with(parent: &Path, tp: u32, prefill: u32, key: &Ed25519KeyPair) -> (std::path::PathBuf, Publisher) {
        fixture_with_capacity(parent, tp, prefill, key, Some(32), None)
    }

    fn fixture_with_capacity(parent: &Path, tp: u32, prefill: u32, key: &Ed25519KeyPair,
                             contract_active: Option<u64>, execution_active: Option<u64>) -> (std::path::PathBuf, Publisher) {
        fixture_named(parent, tp, prefill, key, contract_active, execution_active, &format!("gb10-tp{tp}"))
    }

    fn fixture_named(parent: &Path, tp: u32, prefill: u32, key: &Ed25519KeyPair,
                     contract_active: Option<u64>, execution_active: Option<u64>, deployment_id: &str) -> (std::path::PathBuf, Publisher) {
        let directory = parent.join("core");
        fs::create_dir_all(&directory).unwrap();
        let public_key = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Rank fixture".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let mut ranks = Vec::new();
        for rank in 0..tp {
            let weights = vec![rank as u8 + 1; 128];
            let id = PayloadId::of(&weights);
            let raw = parent.join(format!("weights-{rank}"));
            fs::write(&raw, &weights).unwrap();
            let graph = parent.join(format!("graph-{rank}"));
            fs::write(&graph, b"graph-bytes").unwrap();
            ranks.push(export::PublishRank {
                body: wire::RankBody {
                    rank,
                    deployment_id: deployment_id.into(),
                    context: Some(Default::default()),
                    execution: execution_active.map(|max_active| flare_helios::runtime_core::wire::Execution {
                        max_active, ..Default::default()
                    }),
                    allocations: vec![wire::Allocation {
                        name: "weights".into(),
                        nbytes: 128,
                        alignment: 4096,
                        ..Default::default()
                    }],
                    initializers: vec![wire::Initializer {
                        allocation: "weights".into(),
                        source: Some(wire::PayloadUse {
                            slice: Some(wire::PayloadSlice {
                                payload_id: id.as_bytes().to_vec(),
                                nbytes: 128,
                                ..Default::default()
                            }),
                            role: wire::PayloadRole::Weights as i32,
                        }),
                        ..Default::default()
                    }],
                    graphs: vec![wire::Graph {
                        name: "decode".into(),
                        resource: 0,
                        node_count: 1,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
                payloads: vec![export::PublishPayload {
                    role: wire::PayloadRole::Weights,
                    relative: format!("weights/rank-{rank}.safetensors"),
                    tensor: Some(container::COMPANION_TENSOR.into()),
                    source: container::Slice::new(Arc::new(fs::File::open(&raw).unwrap()), 0, 128)
                        .unwrap().into(),
                    id,
                }],
                resources: vec![export::PublishResource {
                    kind: wire::ExecutableKind::Graph,
                    path: graph,
                    nbytes: 11,
                }],
            });
        }
        let contract = flare_helios::runtime_core::wire::ServingContract {
            model_id: "rank-fixture".into(),
            identity: "rank-fixture-gb10".into(),
            max_sequence_tokens: 1048576,
            prefill_chunk_size: u64::from(prefill),
            max_active: contract_active,
            pages: 1,
            state_rows: 1,
            page_tokens: 1,
            model_contract: Some(flare_helios::runtime_core::wire::ModelContract {
                vocabulary: 8,
                graphs: vec![flare_helios::runtime_core::wire::GraphContract {
                    graph: "decode".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let request = export::PublishRequest {
            core: wire::CoreBody {
                model_identity: "rank-fixture".into(),
                hardware_identity: "gb10".into(),
                frontend: Some(Default::default()),
                sampling_defaults: Some(Default::default()),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "example".into(),
                    official_source: "https://huggingface.co/example/core".into(),
                    development: false,
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![],
            deployments: vec![export::PublishDeployment {
                payloads: vec![],
                body: wire::DeploymentBody {
                    deployment_id: deployment_id.into(),
                    architecture: vec![12, 1],
                    tensor_parallel: tp,
                    contract: Some(contract),
                    cluster: Some(flare_helios::runtime_core::wire::Cluster {
                        world: tp,
                        export_id: "rank-fixture".into(),
                    }),
                    ..Default::default()
                },
                ranks,
            }],
            core_id: [tp as u8; 32],
            public_key,
            accepted: "example".into(),
            no_weights: false,
        };
        export::publish(&request, key, export::Destination::Directory(&directory)).unwrap();
        (directory, publisher)
    }

    #[test]
    fn explicit_deployment_disambiguates_same_tp_catalog_and_binds_rank_payloads() {
        use flare_helios::core::conversion::{combine, CombineRequest};
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path();
        let key = Ed25519KeyPair::from_pkcs8(
            Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap().as_ref()
        ).unwrap();
        let (resident, publisher) = fixture_named(&root.join("resident"), 2, 4096, &key, Some(32), None, "resident");
        let (pooled, _) = fixture_named(&root.join("pooled"), 2, 2048, &key, Some(4), None, "pooled");
        let combined = root.join("combined");
        combine(&CombineRequest {
            sources: &[resident, pooled], output: &combined, publishers: std::slice::from_ref(&publisher),
            accepted: "example", target_accepted: "example", target_publisher: None, key: &key,
        }).unwrap();
        assert!(plan(&combined, std::slice::from_ref(&publisher), 2, 0).is_err());
        assert!(plan_deployment(&combined, std::slice::from_ref(&publisher), 1, 0, Some("resident")).is_err());
        assert!(plan_deployment(&combined, std::slice::from_ref(&publisher), 2, 0, Some("missing")).is_err());
        for (id, prefill, concurrency) in [("resident", 4096, 32), ("pooled", 2048, 4)] {
            for rank in 0..2 {
                let value = plan_deployment(&combined, std::slice::from_ref(&publisher), 2, rank, Some(id)).unwrap();
                assert_eq!(value["deployment"], id);
                assert_eq!(value["contract"]["prefill_chunk_size"], prefill);
                assert_eq!(value["contract"]["max_active"], concurrency);
                VerifiedCore::open_deployment_id(&combined, std::slice::from_ref(&publisher), id, Some(rank))
                    .unwrap().verify_stored_data().unwrap();
            }
        }
    }

    #[test]
    fn combined_tp3_tp4_preserves_distinct_prefills_and_all_rank_selections() {
        use flare_helios::core::conversion::{combine, CombineRequest};
        let temporary = tempfile::tempdir().unwrap();
        let root = std::env::var("SPARKRUN_FLARE_MULTI_FIXTURE")
            .map(std::path::PathBuf::from).unwrap_or_else(|_| temporary.path().to_path_buf());
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let (tp3, publisher) = fixture_with(&root.join("tp3"), 3, 6144, &key);
        let (tp4, _) = fixture_with(&root.join("tp4"), 4, 8192, &key);
        let output = root.join("combined");
        combine(&CombineRequest {
            sources: &[tp3, tp4], output: &output, publishers: std::slice::from_ref(&publisher),
            accepted: "example", target_accepted: "example", target_publisher: None, key: &key,
        }).unwrap();
        fs::write(root.join("publisher.json"), serde_json::to_vec(&vec![publisher.clone()]).unwrap()).unwrap();
        for (tp, prefill) in [(3, 6144), (4, 8192)] {
            for rank in 0..tp {
                let value = plan(&output, std::slice::from_ref(&publisher), tp, rank).unwrap();
                assert_eq!(value["tensor_parallel_sizes"], json!([3, 4]));
                assert_eq!(value["contract"]["prefill_chunk_size"], prefill);
                VerifiedCore::open_tensor_parallel(&output, std::slice::from_ref(&publisher), tp, Some(rank))
                    .unwrap().verify_stored_data().unwrap();
            }
        }
    }

    #[test]
    fn omitted_shared_concurrency_uses_signed_rank_execution() {
        let temporary = tempfile::tempdir().unwrap();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let (directory, publisher) = fixture_with_capacity(temporary.path(), 2, 1536, &key, None, Some(8));
        for rank in 0..2 {
            let value = plan(&directory, std::slice::from_ref(&publisher), 2, rank).unwrap();
            assert_eq!(value["contract"]["max_active"], 8);
            assert_eq!(value["contract"]["prefill_chunk_size"], 1536);
            VerifiedCore::open_tensor_parallel(&directory, std::slice::from_ref(&publisher), 2, Some(rank))
                .unwrap().verify_stored_data().unwrap();
        }
    }

    #[test]
    fn each_rank_plans_and_verifies_without_sibling_payloads() {
        let temporary = tempfile::tempdir().unwrap();
        let (directory, publisher) = fixture(temporary.path());
        for rank in 0..2 {
            let value = plan(&directory, std::slice::from_ref(&publisher), 2, rank).unwrap();
            let names: Vec<_> = value["files"]
                .as_array()
                .unwrap()
                .iter()
                .map(|name| name.as_str().unwrap())
                .collect();
            assert!(names.contains(&format!("weights/rank-{rank}.safetensors").as_str()));
            assert!(!names.contains(&format!("weights/rank-{}.safetensors", 1 - rank).as_str()));
            let local = temporary.path().join(format!("rank-{rank}"));
            fs::create_dir_all(&local).unwrap();
            fs::copy(
                directory.join("model.safetensors"),
                local.join("model.safetensors"),
            )
            .unwrap();
            for name in names {
                let target = local.join(name);
                fs::create_dir_all(target.parent().unwrap()).unwrap();
                fs::copy(directory.join(name), target).unwrap();
            }
            let selected = VerifiedCore::open_tensor_parallel(
                &local,
                std::slice::from_ref(&publisher),
                2,
                Some(rank),
            )
            .unwrap();
            selected.verify_stored_data().unwrap();
            assert!(
                VerifiedCore::open_tensor_parallel(
                    &local,
                    std::slice::from_ref(&publisher),
                    2,
                    Some(1 - rank)
                )
                .is_err()
            );
        }
        let mut wrong = publisher.clone();
        wrong.public_key = [0; 32];
        assert!(plan(&directory, &[wrong], 2, 0).is_err());
        assert!(plan(&directory, std::slice::from_ref(&publisher), 2, 2).is_err());
        // A test-only export lets the Python HTTP integration suite use real signed bytes.
        if let Ok(path) = std::env::var("SPARKRUN_FLARE_TEST_FIXTURE") {
            let target = Path::new(&path);
            fs::create_dir_all(target).unwrap();
            fn copy(source: &Path, destination: &Path) {
                for entry in fs::read_dir(source).unwrap() {
                    let entry = entry.unwrap();
                    let output = destination.join(entry.file_name());
                    if entry.file_type().unwrap().is_dir() {
                        fs::create_dir_all(&output).unwrap();
                        copy(&entry.path(), &output);
                    } else {
                        fs::copy(entry.path(), output).unwrap();
                    }
                }
            }
            copy(&directory, target);
            fs::write(
                target.join("publisher.json"),
                serde_json::to_vec(&vec![publisher]).unwrap(),
            )
            .unwrap();
        }
    }
}
