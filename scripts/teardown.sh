#!/usr/bin/env bash
#
# Delete every Beacon resource, by deleting the resource group that contains
# them. This is the whole point of putting them all in one group.
#
#   ./scripts/teardown.sh
#
# Requires typing the resource group name to confirm. Not a --yes flag and not a
# y/N prompt: this destroys data irreversibly, and the friction should be
# proportional to that rather than to how often you run it.

set -euo pipefail

RESOURCE_GROUP="${RESOURCE_GROUP:-rg-beacon}"

if ! command -v az > /dev/null; then
  echo "Azure CLI not found."
  exit 1
fi

if ! az account show > /dev/null 2>&1; then
  echo "Not logged in. Run 'az login' first."
  exit 1
fi

if ! az group show --name "$RESOURCE_GROUP" > /dev/null 2>&1; then
  echo "Resource group '${RESOURCE_GROUP}' does not exist. Nothing to tear down."
  exit 0
fi

SUBSCRIPTION="$(az account show --query name -o tsv)"

printf '\033[1m\nAbout to permanently delete everything in this resource group.\033[0m\n\n'
echo "  subscription    ${SUBSCRIPTION}"
echo "  resource group  ${RESOURCE_GROUP}"
echo
az resource list --resource-group "$RESOURCE_GROUP" \
  --query "[].{name:name, type:type}" --output table || true
cat <<EOF

This deletes the SQL database and its backups, the storage account and every
landed Parquet partition, and the Function and Container App. None of it is
recoverable.

EOF

read -r -p "Type the resource group name to confirm: " confirm
if [ "$confirm" != "$RESOURCE_GROUP" ]; then
  echo "Did not match. Aborted -- nothing was deleted."
  exit 1
fi

echo
echo "Deleting ${RESOURCE_GROUP}..."
# --no-wait returns immediately; deletion continues server-side and takes a few
# minutes. Check with: az group exists --name rg-beacon
az group delete --name "$RESOURCE_GROUP" --yes --no-wait

cat <<EOF

Deletion started. It continues in the background for a few minutes.

  Check progress:  az group exists --name ${RESOURCE_GROUP}
  Confirm billing: Portal -> Cost Management -> Cost analysis

Your local data is untouched. To clear that too:

  rm -rf data/

EOF
