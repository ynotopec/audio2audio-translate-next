#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${NAMESPACE:?}" "${HOST:?}" "${BIND_IP:?}"
[[ $HOST =~ ^[a-z0-9.-]+$ && $BIND_IP =~ ^[0-9.]+$ ]]
sed -e "s/__HOST__/$HOST/g" -e "s/__IP__/$BIND_IP/g" gateway.yaml | kubectl -n "$NAMESPACE" apply -f -
kubectl -n "$NAMESPACE" rollout status deployment/audio2audio-translate-next --timeout=90s
