//! The native interface links on any build and reports failures without a model.

use std::path::Path;

use lexis_engine::{ChatModel, ChatOptions, Cohere, EngineError};

const MISSING: &str = "/nonexistent/lexis/model.gguf";

fn options(context_tokens: usize) -> ChatOptions<'static> {
    ChatOptions {
        architecture: "any",
        context_tokens,
        speculative: true,
    }
}

#[test]
fn a_missing_speech_model_is_a_native_failure() {
    let missing = Path::new(MISSING);
    assert!(matches!(
        Cohere::load(missing, missing, None),
        Err(EngineError::NativeFailure(_))
    ));
    assert_eq!(
        Cohere::load(Path::new(""), missing, None).err(),
        Some(EngineError::InvalidInput("model path"))
    );
}

#[test]
fn a_chat_model_checks_its_context_size_before_loading() {
    let missing = Path::new(MISSING);
    for context_tokens in [0, usize::MAX] {
        assert_eq!(
            ChatModel::load(missing, options(context_tokens)).err(),
            Some(EngineError::InvalidInput("context size"))
        );
    }
    assert!(matches!(
        ChatModel::load(missing, options(4096)),
        Err(EngineError::NativeFailure(_))
    ));
}
