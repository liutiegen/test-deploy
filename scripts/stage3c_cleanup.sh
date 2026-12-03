#!/usr/bin/env bash
# Stage 3, part C: release every compute resource.
#
# Order matters and is not interchangeable:
#   1. scale to 0        -> stops GPU billing immediately (the only real cost)
#   2. confirm ECS is 0  -> the pool can sit in `removing_nodes` while the
#                           instance still bills; the count is the criterion, not
#                           the pool's desired_size
#   3. delete pods/PVCs  -> PVCs hold PV finalisers, so PVs cannot be deleted
#                           until the claims are gone
#   4. delete nodepool   -> after the nodes are gone, else it recreates them
#   5. delete cluster    -> requires deletion-protection off first
#   6. delete vSwitch/VPC-> VPC deletion fails while any ENI/vSwitch remains
#
# What is deliberately kept: the OSS bucket (the report and raw metrics are the
# deliverable) and the ACR repo (the v8 image reproduces the run). Those cost
# pennies; the GPU node cost 11.75 CNY/h.
set -uo pipefail

REGION="${REGION:-cn-shanghai}"
RG="${RG:-rg-aek7bjcc3u6muxa}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ART="$ROOT/artifacts"; CK="$ROOT/checklists"
STATE="$ART/stage3a_state.env"
NOTIFY="$ROOT/scripts/lib/notify.sh"

say() { printf '\n\033[36m== %s ==\033[0m\n' "$*"; }
log() { echo "  $*"; }
die() { printf '\033[31mFAIL: %s\033[0m\n' "$*" >&2
        bash "$NOTIFY" "[test-deploy/cleanup] FAILED: $*" 2>/dev/null; exit 1; }
val() { grep "^$1=" "$STATE" 2>/dev/null | tail -1 | cut -d= -f2-; }

CLUSTER_ID="${CLUSTER_ID:-$(val CLUSTER_ID)}"
POOL_ID="${POOL_ID:-$(val POOL_ID)}"
VPC_ID="${VPC_ID:-$(val VPC_ID)}"
VSW_NODE="${VSW_NODE:-$(val VSW_NODE)}"
VSW_POD="${VSW_POD:-$(val VSW_POD)}"
KC="${KUBECONFIG_PATH:-$(val KUBECONFIG_PATH)}"
mkdir -p "$CK"

say "1. GPU nodes -> 0 (this is the step that stops the money)"
if [[ -n "$CLUSTER_ID" && -n "$POOL_ID" ]]; then
  aliyun cs PUT "/clusters/$CLUSTER_ID/nodepools/$POOL_ID" --region "$REGION" \
    --header "Content-Type=application/json" \
    --body '{"scaling_group":{"desired_size":0}}' >/dev/null 2>&1 || log "scale call failed (continuing)"
  for i in $(seq 1 30); do
    N=$(aliyun ecs describe-instances --biz-region-id "$REGION" --region "$REGION" \
          --cli-query "Instances.Instance[?ResourceGroupId==\`\"$RG\"\`].InstanceId" 2>/dev/null | jq 'length')
    log "ecs instances: $N"
    [[ "$N" = "0" ]] && break
    sleep 15
  done
  # A pool stuck in removing_nodes still bills. Force-delete leftovers.
  if [[ "$(aliyun ecs describe-instances --biz-region-id "$REGION" --region "$REGION" \
        --cli-query "Instances.Instance[?ResourceGroupId==\`\"$RG\"\`].InstanceId" 2>/dev/null | jq 'length')" != "0" ]]; then
    for id in $(aliyun ecs describe-instances --biz-region-id "$REGION" --region "$REGION" \
                --cli-query "Instances.Instance[?ResourceGroupId==\`\"$RG\"\`].InstanceId" 2>/dev/null | jq -r '.[]'); do
      log "force deleting $id"
      aliyun ecs modify-instance-attribute --instance-id "$id" --biz-region-id "$REGION" \
        --region "$REGION" --deletion-protection false >/dev/null 2>&1 || true
      aliyun ecs delete-instance --instance-id "$id" --biz-force true --force-stop true \
        --region "$REGION" >/dev/null 2>&1 || true
    done
  fi
  log "ecs count now: $(aliyun ecs describe-instances --biz-region-id "$REGION" --region "$REGION" --cli-query "Instances.Instance[?ResourceGroupId==\`\"$RG\"\`].InstanceId" 2>/dev/null | jq 'length')"
else
  log "no cluster/pool recorded; nothing to scale"
fi

say "2. k8s objects (pods before PVCs: a PVC with a running mount never deletes)"
if [[ -n "$KC" && -f "$KC" ]]; then
  K="kubectl --kubeconfig $KC"
  $K -n deploy delete jobs --all --ignore-not-found --cascade=background >/dev/null 2>&1
  $K -n deploy delete pods --all --force --grace-period=0 >/dev/null 2>&1
  $K -n deploy delete pvc --all --ignore-not-found >/dev/null 2>&1
  for i in $(seq 1 15); do
    out=$($K -n deploy get pvc 2>&1)
    grep -q "No resources found" <<<"$out" && break
    sleep 6
  done
  $K delete pv dm-model dm-output dm-bench --ignore-not-found >/dev/null 2>&1
  log "k8s cleanup done"
else
  log "no kubeconfig; skipping in-cluster cleanup"
fi

say "3. node pool"
if [[ -n "$CLUSTER_ID" && -n "$POOL_ID" ]]; then
  aliyun cs DELETE "/clusters/$CLUSTER_ID/nodepools/$POOL_ID" --region "$REGION" \
    --header "Content-Type=application/json" >/dev/null 2>&1 || log "nodepool delete returned non-zero"
  for i in $(seq 1 20); do
    aliyun cs describe-cluster-nodepools --cluster-id "$CLUSTER_ID" --region "$REGION" 2>/dev/null \
      | jq -e --arg p "$POOL_ID" '[.nodepools[]?|select(.nodepool_info.nodepool_id==$p)]|length==0' >/dev/null 2>&1 && break
    sleep 12
  done
  log "node pool removed"
fi

say "4. cluster (deletion protection must be off first)"
if [[ -n "$CLUSTER_ID" ]]; then
  aliyun cs modify-cluster --cluster-id "$CLUSTER_ID" --deletion-protection false \
    --region "$REGION" >/dev/null 2>&1 || true
  sleep 5
  aliyun cs delete-cluster --cluster-id "$CLUSTER_ID" --retain-all-resources false \
    --keep-slb false --region "$REGION" >/dev/null 2>&1 || log "cluster delete returned non-zero"
  sleep 30
  log "cluster delete requested"
fi

say "5. vSwitch + VPC"
for v in "$VSW_NODE" "$VSW_POD"; do
  [[ -z "$v" ]] && continue
  aliyun vpc delete-vswitch --vswitch-id "$v" --region "$REGION" >/dev/null 2>&1 \
    && log "deleted vswitch $v" || log "vswitch $v still in use"
done
if [[ -n "$VPC_ID" ]]; then
  for i in $(seq 1 10); do
    aliyun vpc delete-vpc --vpc-id "$VPC_ID" --region "$REGION" >/dev/null 2>&1 && { log "deleted vpc $VPC_ID"; break; }
    sleep 15
  done
fi

say "6. verify nothing billable is left"
ECS=$(aliyun ecs describe-instances --biz-region-id "$REGION" --region "$REGION" \
      --cli-query "Instances.Instance[?ResourceGroupId==\`\"$RG\"\`].InstanceId" 2>/dev/null | jq 'length')
CLS=$(aliyun cs describe-clusters-v1 --region "$REGION" 2>/dev/null | jq -r '[.clusters[]?|select(.resource_group_id=="'"$RG"'")]|length')
DISK=$(aliyun ecs describe-disks --biz-region-id "$REGION" --region "$REGION" \
      --cli-query "Disks.Disk[?ResourceGroupId==\`\"$RG\"\`].DiskId" 2>/dev/null | jq 'length')
SNAP=$(aliyun ecs describe-snapshots --biz-region-id "$REGION" --region "$REGION" \
      --cli-query "Snapshots.Snapshot[?ResourceGroupId==\`\"$RG\"\`].SnapshotId" 2>/dev/null | jq 'length')

{
  echo "# Checklist - cleanup"
  echo
  echo "generated: $(date -u +%FT%TZ)"
  echo
  echo "| resource | remaining in $RG |"
  echo "|---|---|"
  echo "| ECS instances | $ECS |"
  echo "| ACK clusters | $CLS |"
  echo "| disks | $DISK |"
  echo "| snapshots | $SNAP |"
} > "$CK/cleanup.md"
cat "$CK/cleanup.md"

if [[ "$ECS" = "0" && "$CLS" = "0" ]]; then
  log "compute released"
else
  echo "  WARNING: ECS=$ECS CLS=$CLS -- check $CK/cleanup.md" >&2
fi

bash "$NOTIFY" "[test-deploy] cleanup done: ecs=$ECS clusters=$CLS" 2>/dev/null
say "CLEANUP FINISHED"