//! Check the WebSocket server with real GPU inference.

use std::{net::SocketAddr, time::Duration};

use anyhow::{Context, Result, ensure};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::oneshot,
    time::{self, timeout},
};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async, tungstenite::Message};

type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

async fn health(address: SocketAddr) -> Result<Value> {
    let mut stream = TcpStream::connect(address).await?;
    stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await?;
    let mut response = String::new();
    stream.read_to_string(&mut response).await?;
    let (headers, body) = response.split_once("\r\n\r\n").context("HTTP response")?;
    let status: Value = serde_json::from_str(body)?;
    if status["ready"] == true {
        ensure!(headers.starts_with("HTTP/1.1 200"));
    } else {
        ensure!(headers.starts_with("HTTP/1.1 503"));
    }
    Ok(status)
}

async fn connect(address: SocketAddr) -> Result<Socket> {
    let (socket, _) = connect_async(format!("ws://{address}/v1/dictation")).await?;
    Ok(socket)
}

async fn send(socket: &mut Socket, json: Value) -> Result<()> {
    socket.send(Message::Text(json.to_string().into())).await?;
    Ok(())
}

async fn expect(socket: &mut Socket, id: Option<&str>, kind: &str) -> Result<Value> {
    let msg = socket.next().await.context("unexpected websocket EOF")??;
    let event: Value = serde_json::from_str(msg.to_text()?)?;
    assert_eq!(event["kind"], kind);
    assert_eq!(event["id"], json!(id));
    Ok(event)
}

/// Replay prepared recordings through the public HTTP surface. Never print
/// the fixture contents or a model response.
#[tokio::test]
#[ignore = "requires a GPU, both models and the prepared replay"]
async fn websocket_reuse_after_interrupted_corrections() -> Result<()> {
    use lexis_server::{ServerConfig, config::Config, serve};
    use std::{env, fs, path::PathBuf};
    let directory = PathBuf::from(env::var("LEXIS_MODEL_DIR")?);
    let replay = PathBuf::from(env::var("LEXIS_REPLAY")?);
    let first = fs::read(replay.join("0.pcm"))?;
    let next = fs::read(replay.join("7.pcm"))?;
    let resources: Value = serde_json::from_str(include_str!("fixtures/cohere_fr.json"))?;
    let terms = |case: &str| {
        resources["tokenization_cases"]
            .as_array()?
            .iter()
            .find(|f| f["case"] == case)?
            .get("terms")?
            .as_array()
    };
    let original = terms("clean_codex_pilot5").context("missing initial terms")?;
    let commands = terms("clean_codex_pilot6_slash").context("missing replacement terms")?;
    let oracle: Value = serde_json::from_slice(&fs::read(replay.join("cohere.json"))?)?;
    let expected = oracle
        .pointer("/clips/7/whole/gguf_text_sha256")
        .and_then(Value::as_str)
        .context("missing short-clip oracle")?;
    let config = ServerConfig {
        model: directory.join("cohere-decoder-bf16.gguf"),
        mmproj: directory.join("cohere-mmproj-bf16.gguf"),
        proofreader: Some(env::var("LEXIS_PROOFREADER")?.into()),
        profiles: None,
        language: "fr".into(),
        language_pack: None,
        config: Config::default(),
    };
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    let (shutdown, signal) = oneshot::channel();
    let server = serve(listener, config, async {
        signal.await.map_err(std::io::Error::other)
    });
    let requests = async {
        const ID: &str = "reused";
        for disconnect in [true, false] {
            for (fresh, pcm, dictionary) in [(false, &first, original), (true, &next, commands)] {
                loop {
                    let s = health(address).await?;
                    if s["ready"] == true && s["busy"] == false {
                        ensure!(s["proofreader"] == true);
                        break;
                    }
                    time::sleep(Duration::from_millis(10)).await;
                }
                let mut socket = connect(address).await?;
                send(
                    &mut socket,
                    json!({"op":"open","id":ID,"correction":true,
                    "dictionary":dictionary,"first_preview_ms":65535}),
                )
                .await?;
                let ack = expect(&mut socket, Some(ID), "opened").await?;
                ensure!(
                    ack["correction_ready"] == true && ack["dictionary_size"] == dictionary.len()
                );
                for part in pcm.chunks(32000) {
                    socket.send(Message::Binary(part.to_vec().into())).await?;
                }
                send(&mut socket, json!({"op":"finish"})).await?;
                expect(&mut socket, Some(ID), "commit").await?;
                let raw = expect(&mut socket, Some(ID), "raw").await?;
                if fresh {
                    let text = raw["text"].as_str().context("missing raw text")?;
                    ensure!(
                        format!("{:x}", Sha256::digest(text.as_bytes())) == expected,
                        "wrong ASR text after reuse"
                    );
                    let result = expect(&mut socket, Some(ID), "final").await?;
                    ensure!(
                        result["status"] == "ok" && result["text"] == raw["text"],
                        "correction changed the short clip"
                    );
                    expect(&mut socket, Some(ID), "end").await?;
                } else if !disconnect {
                    send(&mut socket, json!({"op":"cancel"})).await?;
                    let end = expect(&mut socket, Some(ID), "end").await?;
                    ensure!(end["status"] == "cancelled");
                }
            }
        }
        shutdown
            .send(())
            .map_err(|_| anyhow::anyhow!("premature shutdown"))?;
        Ok::<(), anyhow::Error>(())
    };
    timeout(Duration::from_secs(120), async {
        tokio::try_join!(server, requests)
    })
    .await??;
    Ok(())
}
