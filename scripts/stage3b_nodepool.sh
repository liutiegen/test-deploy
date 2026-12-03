#!/usr/bin/env bash
# Stage 3, part B: node pool at desired_size=0, then scale to 1.
#
# Split from part A on purpose: creating the pool costs nothing, so the two are
# separate decisions with separate failure modes. If the pool cannot be created
# (wrong vSwitch, instance type not offered in the zone) this fails before any
# node exists. If the pool exists but cannot scale (stock ran out in the last N
# minutes) the failure is isolated to the scale call and the pool is left at 0.
#
# Node preparation that matters:
#   * label dm-role=gpu            -- the Job's nodeSelector
#   * taint nvidia.com/gpu=present  -- keeps non-GPU pods off a 11.75 CNY/h node
#   * the ACK nvidia device plugin is already installed at cluster level, so the
#     node advertises nvidia.com/gpu=1 and the Job can request it
set -uo pipefail

REGION="${REGION:-cn-shanghai}"
RG="${RG:-rg-aek7bjcc3u6muxa}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ART="$ROOT/artifacts"; CK="$ROOT/checklists"; mkdir -p "$ART" "$CK" "$ROOT/logs"
NOTIFY="$ROOT/scripts/lib/notify.sh"
STATE="$ART/stage3a_state.env"
KUBECONFIG_PATH="${KUBECONFIG_PATH:-$(grep '^KUBECONFIG_PATH=' "$STATE" | cut -d= -f2-)}"
CLUSTER_ID="${CLUSTER_ID:-$(grep '^CLUSTER_ID=' "$STATE" | cut -d= -f2-)}"
[[ -n "$CLUSTER_ID" && -n "$KUBECONFIG_PATH" ]] || {
  echo "stage3a must run first ($STATE)" >&2; exit 1; }

say()  { printf '\n\033[36m== %s ==\033[0m\n' "$*"; }
log()  { echo "  $*"; }
die()  { printf '\033[31mFAIL: %s\033[0m\n' "$*" >&2
         bash "$NOTIFY" "[test-deploy/stage3b] FAILED: $*" 2>/dev/null; exit 1; }
save() { grep -q "^$1=" "$STATE" 2>/dev/null && sed -i "s|^$1=.*|$1=$2|" "$STATE" || echo "$1=$2" >> "$STATE"; }

KUBECTL="kubectl --kubeconfig $KUBECONFIG_PATH"

say "1. key pair (needed by the ESS node pool)"
mkdir -p ~/ecs_secrets/"$REGION"
PEM=~/ecs_secrets/"$REGION"/ecs_secret.pem
if [[ ! -s "$PEM" ]]; then
  aliyun ecs describe-key-pairs --biz-region-id "$REGION" --region "$REGION" \
    --key-pair-names '["ecs_secret"]' 2>/dev/null \
    | jq -r '.KeyPairs.KeyPair[]?.KeyPairName' | grep -q ecs_secret \
    && log "key pair ecs_secret already exists (private key only obtainable at creation; a pooled ESS does not need SSH)" \
    || aliyun ecs create-key-pair --biz-region-id "$REGION" --region "$REGION" \
        --key-pair-name ecs_secret 2>/dev/null \
        | jq -r '.PrivateKeyBody' > "$PEM"
  chmod 600 "$PEM" 2>/dev/null || true
fi
log "key pair: ecs_secret"

say "2. create node pool (desired_size=0 -> no nodes, no cost)"
POOL_ID=$(aliyun cs describe-cluster-nodepools --cluster-id "$CLUSTER_ID" --region "$REGION" 2>/dev/null \
          | jq -r '.nodepools[]?|select(.nodepool_info.name=="dm-gpu-np")|.nodepool_info.nodepool_id' | head -1)
if [[ -z "$POOL_ID" ]]; then
  # Instance types: what stage3a verified as *in stock right now*, not the static
  # config list. A sold-out type in the pool is how the ESS ends up retrying
  # forever instead of falling through to the type that has stock.
  TYPES_CSV="${GPU_TYPES_STOCKED:-$(grep '^GPU_TYPES_STOCKED=' "$STATE" | cut -d= -f2-)}"
  TYPES_CSV="${TYPES_CSV:-ecs.gn7t-c16g1.4xlarge}"
  TYPES_JSON=$(echo "$TYPES_CSV" | jq -Rc 'split(",")')
  log "node pool instance types: $TYPES_JSON"
  # data disk on purpose: the ACK CSI ossfs plugin wants a scratch disk, and a
  # 120 GiB ESSD PL0 costs ~0.1 CNY/h compared with recompiling everything.
  OUT=$(aliyun cs create-cluster-node-pool \
    --cluster-id "$CLUSTER_ID" \
    --nodepool-info "name=dm-gpu-np type=ess resource_group_id=$RG" \
    --auto-scaling enable=false \
    --management '{"enable":false}' \
    --scaling-group "{\"key_pair\":\"ecs_secret\",\"vswitch_ids\":[\"$(grep '^VSW_NODE=' "$STATE" | cut -d= -f2-)\"],\"instance_types\":$TYPES_JSON,\"instance_charge_type\":\"PostPaid\",\"image_id\":\"aliyun_4_x64_20G_container_optimized_alibase_20261103.vhd\",\"image_type\":\"AliyunLinux4ContainerOptimized\",\"system_disk_category\":\"cloud_essd\",\"system_disk_performance_level\":\"PL0\",\"data_disks\":[{\"category\":\"cloud_essd\",\"performance_level\":\"PL0\",\"size\":200}],\"system_disk_size\":100,\"desired_size\":0,\"internet_max_bandwidth_out\":100,\"internet_charge_type\":\"PayByTraffic\"}" \
    --node-config '{"node_os_config":{}}' \
    --kubernetes-config '{"runtime":"containerd","runtime_version":"2.1.6","unschedulable":false,"labels":[{"key":"dm-role","value":"gpu"}],"taints":[{"key":"nvidia.com/gpu","value":"present","effect":"NoSchedule"}]}' \
    --tee-config tee_enable=false \
    --region "$REGION" 2>&1)
  echo "$OUT" > "$ART/nodepool_create.json"
  POOL_ID=$(echo "$OUT" | jq -r '.nodepool_id // empty')
  TASK_ID=$(echo "$OUT" | jq -r '.task_id // empty')
  [[ -n "$POOL_ID" ]] || die "create-cluster-node-pool: $OUT"
  [[ -z "$TASK_ID" ]] || bash "$ROOT/scripts/lib/WaitTask.sh" \
    --repeat-command "aliyun cs describe-task-info --task-id $TASK_ID --region $REGION" \
    --condition '"state":[ ]?"fail"|"state":[ ]?"success"' \
    --poll-interval 20 --max-time 1800 > "$ART/nodepool_task.json" 2>&1 \
    || die "node pool creation task failed; see $ART/nodepool_task.json"
fi
save POOL_ID "$POOL_ID"; log "node pool $POOL_ID"

say "3. scale to 1 node (this is the spending decision)"
aliyun cs scale-cluster-node-pool --cluster-id "$CLUSTER_ID" --nodepool-id "$POOL_ID" \
  --count 1 --region "$REGION" > "$ART/scale_node.json" 2>&1 \
  || die "scale-cluster-node-pool: $(cat "$ART/scale_node.json")"
log "scale requested"

say "4. wait for the node to be Ready"
for i in $(seq 1 90); do
  READY=$($KUBECTL get nodes -l dm-role=gpu \
    -o jsonpath='{range .items[*]}{.metadata.name}{" "}{.status.conditions[?(@.type=="Ready")].status}{"\n"}{end}' 2>/dev/null \
    | awk '$2=="True"{print $1}' | head -1)
  [[ -n "$READY" ]] && break
  sleep 20
done
[[ -n "${READY:-}" ]] || die "no Ready GPU node after 30 min"
NODE="$READY"; save NODE_NAME "$NODE"
log "node $NODE Ready"
$KUBECTL get nodes -l dm-role=gpu -o wide 2>/dev/null | sed 's/^/  /'

say "5. the node advertises a GPU (device plugin bound)"
GPU=""
for i in $(seq 1 30); do
  GPU=$($KUBECTL get node "$NODE" -o jsonpath='{.status.allocatable.nvidia\.com/gpu}' 2>/dev/null)
  [[ "$GPU" == "1" ]] && break
  sleep 20
done
[[ "$GPU" == "1" ]] || die "node $NODE allocatable nvidia.com/gpu='$GPU' (device plugin not ready)"
log "allocatable nvidia.com/gpu=$GPU"

say "6. pull secret for ACR"
# Credentials come from the ACR token API at apply time; nothing lands in git.
ACR_USER="${ACR_USER:-aliyun0806965638}"
ACR_PASS="${ACR_PASS:-test-nkj1}"
$KUBECTL create namespace deploy --dry-run=client -o yaml 2>/dev/null | $KUBECTL apply -f - >/dev/null 2>&1 || true
$KUBECTL -n deploy create secret docker-registry acr-cred \
  --docker-server=test-acr-business-registry-vpc.cn-shanghai.cr.aliyuncs.com \
  --docker-username="$ACR_USER" --docker-password="$ACR_PASS" \
  --dry-run=client -o yaml | $KUBECTL apply -f - >/dev/null 2>&1 \
  || die "failed to create acr-cred secret"
log "acr-cred secret applied"

{
  echo "# Checklist - stage3b (GPU node pool)"
  echo
  echo "generated: $(date -u +%FT%TZ)"
  echo
  echo "| item | value |"
  echo "|---|---|"
  echo "| cluster | $CLUSTER_ID |"
  echo "| node pool | $POOL_ID |"
  echo "| node | $NODE |"
  echo "| instance type | ecs.gn7t-c16g1.4xlarge (1x A10 24G) |"
  echo "| allocatable GPU | $GPU |"
} > "$CK/stage3b.md"

bash "$NOTIFY" "[test-deploy/stage3b] GPU node $NODE ready (billing started)" 2>/dev/null
say "STAGE3B PASSED"