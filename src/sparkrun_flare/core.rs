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

fn plan(primary: &Path, profiles: &[Publisher], tp: u32, rank: u32) -> Result<Value> {
    if tp == 0 || rank >= tp {
        return Err("rank must be within the selected TP size".into());
    }
    let metadata = Metadata::open(primary)?;
    let catalog = protection::verify_metadata(&metadata, profiles, Selection::Catalog)?;
    let mut matches = Vec::new();
    for index in 0..catalog.core().deployments.len() {
        if catalog.deployment_body(index)?.tensor_parallel == tp {
            matches.push(index);
        }
    }
    if matches.len() != 1 {
        return Err("SPARKRUN_FLARE_UNAVAILABLE core must have exactly one deployment with the requested TP size".into());
    }
    let deployment = catalog.deployment_body(matches[0])?;
    let architecture = deployment.architecture;
    let contract = deployment.contract;
    let verified = catalog.into_deployment(matches[0], Some(rank))?;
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
    Ok(json!({"rank": rank, "tensor_parallel": tp, "files": files, "architecture": architecture,
        "contract": contract.map(|value| json!({"max_sequence_tokens": value.max_sequence_tokens,
            "prefill_chunk_size": value.prefill_chunk_size, "max_active": value.max_active,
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
    if args.len() != expected {
        return Err(
            "usage: sparkrun-flare-core plan|verify|accept PRIMARY PROFILE TP RANK [TRUST_STORE]"
                .into(),
        );
    }
    let profiles: Vec<Publisher> = serde_json::from_slice(&fs::read(&args[3])?)?;
    let tp: u32 = args[4].parse()?;
    let rank: u32 = args[5].parse()?;
    let value = plan(Path::new(&args[2]), &profiles, tp, rank)?;
    match args[1].as_str() {
        "plan" => {}
        "verify" => {
            let core = VerifiedCore::open_tensor_parallel(
                Path::new(&args[2]),
                &profiles,
                tp,
                if tp > 1 { Some(rank) } else { None },
            )?;
            core.verify_stored_data()?;
        }
        "accept" => {
            let review = flare::trust::review(
                Path::new(&args[2]),
                &flare::trust::ReviewOptions {
                    publisher_keys: vec![args[3].clone().into()],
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
        let directory = parent.join("core");
        fs::create_dir_all(&directory).unwrap();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Rank fixture".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let mut ranks = Vec::new();
        for rank in 0..2 {
            let weights = vec![rank as u8 + 1; 128];
            let id = PayloadId::of(&weights);
            let raw = parent.join(format!("weights-{rank}"));
            fs::write(&raw, &weights).unwrap();
            let graph = parent.join(format!("graph-{rank}"));
            fs::write(&graph, b"graph-bytes").unwrap();
            ranks.push(export::PublishRank {
                body: wire::RankBody {
                    rank,
                    deployment_id: "gb10-tp2".into(),
                    context: Some(Default::default()),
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
                        .unwrap(),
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
            max_sequence_tokens: 8,
            prefill_chunk_size: 1,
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
                    deployment_id: "gb10-tp2".into(),
                    architecture: vec![12, 1],
                    tensor_parallel: 2,
                    contract: Some(contract),
                    cluster: Some(flare_helios::runtime_core::wire::Cluster {
                        world: 2,
                        export_id: "rank-fixture".into(),
                    }),
                    ..Default::default()
                },
                ranks,
            }],
            core_id: [31; 32],
            public_key,
            accepted: "example".into(),
            no_weights: false,
        };
        export::publish(&request, &key, export::Destination::Directory(&directory)).unwrap();
        (directory, publisher)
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
