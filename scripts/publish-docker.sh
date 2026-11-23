#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-xflyhack/llm-shield-proxy}"
BUILDER="${BUILDER:-proxy-builder}"
PLATFORMS="${PLATFORMS:-linux/amd64,linux/arm64}"

cd "$ROOT"

[[ -f Dockerfile ]] || { echo "Dockerfile 不存在: $ROOT/Dockerfile" >&2; exit 2; }
command -v docker >/dev/null 2>&1 || { echo "未安装 docker" >&2; exit 2; }
docker info >/dev/null

if [[ -n "$(git status --porcelain)" ]]; then
  echo "工作区存在未提交改动，拒绝发布：" >&2
  git status --short >&2
  exit 2
fi

GIT_SHA="$(git rev-parse --short=7 HEAD)"
COMMIT_TAG="git-$GIT_SHA"

if ! docker buildx inspect "$BUILDER" >/dev/null 2>&1; then
  echo "创建多架构 builder: $BUILDER"
  docker buildx create --name "$BUILDER" --driver docker-container --use
fi
docker buildx inspect "$BUILDER" --bootstrap >/dev/null

echo "准备发布镜像："
echo "  $IMAGE:latest"
echo "  $IMAGE:$COMMIT_TAG"
echo "  platforms=$PLATFORMS"

docker buildx build \
  --builder "$BUILDER" \
  --platform "$PLATFORMS" \
  --tag "$IMAGE:latest" \
  --tag "$IMAGE:$COMMIT_TAG" \
  --push \
  .

echo "验证远端多架构 manifest："
docker buildx imagetools inspect "$IMAGE:$COMMIT_TAG"

echo "发布完成：$IMAGE:$COMMIT_TAG"
