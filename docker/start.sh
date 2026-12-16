#!/usr/bin/env bash
# Start one private resident server. The host SSH tunnel terminates on loopback.
set -euo pipefail

fail() {
    echo "$1" >&2
    exit 1
}

# Docker's -v syntax interprets relative names as volumes and ':' as a separator.
check_mount() {
    [[ $1 == /* && $1 != *:* && $1 != *[[:cntrl:]]* && -r $1 ]] ||
        fail "Use absolute, readable paths without colons or control characters"
}

check_gguf() {
    check_mount "$1"
    [[ -f $1 && $1 == *.[gG][gG][uU][fF] ]] || fail "Set $2 to a GGUF file (.gguf)"
}

(( $# == 0 )) || fail "Configure docker/start.sh with environment variables only"
: "${LEXIS_MODEL:?Set LEXIS_MODEL to the speech decoder GGUF}"
: "${LEXIS_MMPROJ:?Set LEXIS_MMPROJ to the matching audio encoder GGUF}"
: "${LEXIS_LANGUAGE:?Set LEXIS_LANGUAGE to the language identifier of the speech model}"
check_gguf "$LEXIS_MODEL" LEXIS_MODEL
check_gguf "$LEXIS_MMPROJ" LEXIS_MMPROJ
[[ $LEXIS_LANGUAGE =~ ^[a-z]{2,16}$ ]] ||
    fail "Set LEXIS_LANGUAGE to 2 to 16 lowercase ASCII letters"

container=${LEXIS_CONTAINER:-lexis-server}
port=${LEXIS_PORT:-8765}
image=${LEXIS_SERVICE_IMAGE:-lexis:native}
[[ $image != -* && $image != *[[:space:][:cntrl:]]* ]] || fail "Invalid LEXIS_SERVICE_IMAGE"
[[ $container =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || fail "Invalid LEXIS_CONTAINER"
if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
    fail "Set LEXIS_PORT to an integer between 1 and 65535"
fi

mounts=(-v "$LEXIS_MODEL:/model.gguf:ro" -v "$LEXIS_MMPROJ:/mmproj.gguf:ro")
args=(--model /model.gguf --mmproj /mmproj.gguf --language "$LEXIS_LANGUAGE")
if [[ -n ${LEXIS_ADAPTER:-} ]]; then
    check_gguf "$LEXIS_ADAPTER" LEXIS_ADAPTER
    mounts+=(-v "$LEXIS_ADAPTER:/adapter.gguf:ro")
    args+=(--adapter /adapter.gguf)
fi
if [[ -n ${LEXIS_LANGUAGE_PACK:-} ]]; then
    check_mount "$LEXIS_LANGUAGE_PACK"
    [[ -f $LEXIS_LANGUAGE_PACK && $LEXIS_LANGUAGE_PACK == *.[jJ][sS][oO][nN] ]] ||
        fail "Set LEXIS_LANGUAGE_PACK to a JSON file (.json)"
    mounts+=(-v "$LEXIS_LANGUAGE_PACK:/language-pack.json:ro")
    args+=(--language-pack /language-pack.json)
fi
if [[ -n ${LEXIS_PROFILES:-} ]]; then
    check_mount "$LEXIS_PROFILES"
    [[ -f $LEXIS_PROFILES ]] || fail "Missing vocabulary profiles"
    mounts+=(-v "$LEXIS_PROFILES:/profiles.json:ro")
    args+=(--profiles /profiles.json)
fi
if [[ -n ${LEXIS_PROOFREADER:-} ]]; then
    check_gguf "$LEXIS_PROOFREADER" LEXIS_PROOFREADER
    mounts+=(-v "$LEXIS_PROOFREADER:/proofreader.gguf:ro")
    args+=(--proofreader /proofreader.gguf)
fi
if [[ -n ${LEXIS_CONFIG:-} ]]; then
    check_mount "$LEXIS_CONFIG"
    [[ -f $LEXIS_CONFIG && $LEXIS_CONFIG == *.[jJ][sS][oO][nN] ]] ||
        fail "Set LEXIS_CONFIG to a JSON file (.json)"
    mounts+=(-v "$LEXIS_CONFIG:/config.json:ro")
    args+=(--config /config.json)
fi

# Preserve the image's unprivileged user when launched by root.
uid=$(id -u)
if [[ $uid == 0 ]]; then
    user=65532:65532
else
    user="$uid:$(id -g)"
fi
exec docker run --detach --name "$container" \
    --gpus all --user "$user" -e USER=runner -e LOGNAME=runner \
    --cap-drop=ALL --security-opt=no-new-privileges \
    --pull=never --read-only --tmpfs "/tmp:rw,nodev,nosuid,noexec,mode=1777" \
    -e HOME=/tmp -e LEXIS_TRACE_UNTIL -p "127.0.0.1:$port:8765" \
    "${mounts[@]}" "$image" "${args[@]}"
