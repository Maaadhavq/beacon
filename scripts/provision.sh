#!/usr/bin/env bash
#
# Provision Beacon's Azure resources. Idempotent: every step creates only if
# absent, so re-running after a failure resumes rather than duplicates.
#
#   ./scripts/provision.sh                 # interactive, prints costs and asks first
#   LOCATION=eastus ./scripts/provision.sh
#   ./scripts/provision.sh --yes           # skip the confirmation prompt
#
# Every resource below is free-tier or serverless-with-auto-pause. The script
# prints the expected monthly cost and waits for confirmation before creating
# anything. See docs/COSTS.md for the full table.
#
# ---------------------------------------------------------------------------
# TWO THINGS TO CHECK BEFORE RUNNING, both specific to Azure for Students:
#
# 1. REGION POLICY. Student subscriptions carry an "Allowed resource deployment
#    regions" policy limiting you to roughly five regions, and the list varies
#    per account. If creation fails with a policy violation, run:
#        az policy assignment list --query "[].parameters" -o json
#    and set LOCATION to one that is permitted.
#
# 2. SQL FREE OFFER. The 100,000 vCore-second/month free offer is documented as
#    incompatible with the "Azure for Students Starter" tier. This script tries
#    to use it and falls back to plain serverless (billed against your credit,
#    but auto-paused) if the flag is rejected.
# ---------------------------------------------------------------------------

set -euo pipefail

RESOURCE_GROUP="${RESOURCE_GROUP:-rg-beacon}"
LOCATION="${LOCATION:-centralindia}"
# Storage account names must be globally unique, 3-24 chars, lowercase alnum.
SUFFIX="${SUFFIX:-$(date +%s | tail -c 6)}"
STORAGE_ACCOUNT="${STORAGE_ACCOUNT:-stbeacon${SUFFIX}}"
SQL_SERVER="${SQL_SERVER:-sql-beacon-${SUFFIX}}"
SQL_DB="${SQL_DB:-beacon}"
SQL_ADMIN="${SQL_ADMIN:-beaconadmin}"
FUNCTION_APP="${FUNCTION_APP:-beacon-loader-${SUFFIX}}"
CONTAINERAPP_ENV="${CONTAINERAPP_ENV:-cae-beacon}"
CONTAINER_APP="${CONTAINER_APP:-beacon-api}"
LOG_WORKSPACE="${LOG_WORKSPACE:-log-beacon}"
APP_INSIGHTS="${APP_INSIGHTS:-appi-beacon}"
BLOB_CONTAINER="${BLOB_CONTAINER:-raw}"
IMAGE="${IMAGE:-mcr.microsoft.com/k8se/quickstart:latest}"

bold() { printf '\033[1m%s\033[0m\n' "$1"; }
step() { printf '\n\033[1m==> %s\033[0m\n' "$1"; }
have() { [ -n "$(eval "$1" 2>/dev/null)" ]; }

if ! command -v az > /dev/null; then
  echo "Azure CLI not found. Install it:  winget install -e --id Microsoft.AzureCLI"
  exit 1
fi

if ! az account show > /dev/null 2>&1; then
  echo "Not logged in. Run 'az login' first."
  echo "Note: Azure for Students is granted against your ACADEMIC email, not a personal one."
  exit 1
fi

SUBSCRIPTION="$(az account show --query name -o tsv)"

bold "Beacon provisioning plan"
cat <<EOF

  subscription     ${SUBSCRIPTION}
  resource group   ${RESOURCE_GROUP}
  location         ${LOCATION}

  RESOURCE                     SKU                              EXPECTED COST
  ---------------------------  -------------------------------  -------------
  Storage account              StorageV2 LRS Hot                < Rs 5/month
  Azure SQL Database           GP serverless, free offer,       Rs 0
                               auto-pause after 60 min
  Function App                 Consumption (Y1) Linux           Rs 0
  Container App                Consumption, min-replicas 0      Rs 0
  Log Analytics + App Insights Pay-as-you-go, 5 GB/mo free      Rs 0
  Container registry           Docker Hub (ACR Basic is ~\$5)    Rs 0
  ---------------------------  -------------------------------  -------------
  TOTAL                                                         ~Rs 0-20/month

  The only things that can bill you:
    - Azure SQL, IF the free offer is unavailable AND you exceed the free grant.
      This script sets exhaustion behaviour to AutoPause so that cannot happen
      silently.
    - Log Analytics beyond 5 GB/month ingestion. Beacon logs kilobytes.
    - Blob egress. Negligible at this scale.

  Set a budget alert before continuing:
    Portal -> Cost Management -> Budgets -> Add (Rs 100, alert at 80%)

EOF

if [ "${1:-}" != "--yes" ]; then
  read -r -p "Create these resources? [y/N] " reply
  case "$reply" in [yY]*) ;; *) echo "Aborted."; exit 0 ;; esac
fi

SQL_PASSWORD="${SQL_PASSWORD:-}"
if [ -z "$SQL_PASSWORD" ]; then
  read -r -s -p "Choose a SQL admin password (16+ chars, mixed case, digit, symbol): " SQL_PASSWORD
  echo
fi

step "Resource group"
az group create --name "$RESOURCE_GROUP" --location "$LOCATION" --output none
echo "  ${RESOURCE_GROUP} ready"

step "Storage account (landing zone + Function runtime storage)"
if ! az storage account show -n "$STORAGE_ACCOUNT" -g "$RESOURCE_GROUP" > /dev/null 2>&1; then
  az storage account create \
    --name "$STORAGE_ACCOUNT" --resource-group "$RESOURCE_GROUP" \
    --location "$LOCATION" --sku Standard_LRS --kind StorageV2 \
    --min-tls-version TLS1_2 --allow-blob-public-access false --output none
fi
STORAGE_CONNECTION="$(az storage account show-connection-string \
  -n "$STORAGE_ACCOUNT" -g "$RESOURCE_GROUP" --query connectionString -o tsv)"
az storage container create --name "$BLOB_CONTAINER" \
  --connection-string "$STORAGE_CONNECTION" --output none
echo "  ${STORAGE_ACCOUNT}/${BLOB_CONTAINER} ready"

step "Azure SQL server"
if ! az sql server show -n "$SQL_SERVER" -g "$RESOURCE_GROUP" > /dev/null 2>&1; then
  az sql server create \
    --name "$SQL_SERVER" --resource-group "$RESOURCE_GROUP" --location "$LOCATION" \
    --admin-user "$SQL_ADMIN" --admin-password "$SQL_PASSWORD" --output none
fi
# Azure SQL denies every IP by default. Both rules are needed: one so the
# Container App and Function can reach it, one so you can.
az sql server firewall-rule create -g "$RESOURCE_GROUP" -s "$SQL_SERVER" \
  -n AllowAzureServices --start-ip-address 0.0.0.0 --end-ip-address 0.0.0.0 --output none
MY_IP="$(curl -fsS https://api.ipify.org || echo '')"
if [ -n "$MY_IP" ]; then
  az sql server firewall-rule create -g "$RESOURCE_GROUP" -s "$SQL_SERVER" \
    -n AllowMyIP --start-ip-address "$MY_IP" --end-ip-address "$MY_IP" --output none
  echo "  firewall open for ${MY_IP}"
fi

step "Azure SQL database (serverless, auto-pause)"
if ! az sql db show -n "$SQL_DB" -s "$SQL_SERVER" -g "$RESOURCE_GROUP" > /dev/null 2>&1; then
  # Try the free offer first. AutoPause on exhaustion means the database becomes
  # unavailable until next month rather than starting to bill -- which is the
  # entire point when there is no card on the account.
  if ! az sql db create \
      --name "$SQL_DB" --server "$SQL_SERVER" --resource-group "$RESOURCE_GROUP" \
      --edition GeneralPurpose --compute-model Serverless --family Gen5 --capacity 1 \
      --auto-pause-delay 60 --backup-storage-redundancy Local \
      --use-free-limit --free-limit-exhaustion-behavior AutoPause \
      --output none 2>/dev/null; then
    echo "  free offer unavailable on this subscription -- falling back to"
    echo "  serverless billed against your credit (still auto-pauses at 60 min)"
    az sql db create \
      --name "$SQL_DB" --server "$SQL_SERVER" --resource-group "$RESOURCE_GROUP" \
      --edition GeneralPurpose --compute-model Serverless --family Gen5 --capacity 1 \
      --min-capacity 0.5 --auto-pause-delay 60 --backup-storage-redundancy Local \
      --output none
  fi
fi
DATABASE_URL="mssql+pymssql://${SQL_ADMIN}:${SQL_PASSWORD}@${SQL_SERVER}.database.windows.net:1433/${SQL_DB}"
echo "  ${SQL_SERVER}/${SQL_DB} ready"

step "Log Analytics + Application Insights"
if ! az monitor log-analytics workspace show -n "$LOG_WORKSPACE" -g "$RESOURCE_GROUP" > /dev/null 2>&1; then
  az monitor log-analytics workspace create \
    --workspace-name "$LOG_WORKSPACE" --resource-group "$RESOURCE_GROUP" \
    --location "$LOCATION" --output none
fi
WORKSPACE_ID="$(az monitor log-analytics workspace show \
  -n "$LOG_WORKSPACE" -g "$RESOURCE_GROUP" --query id -o tsv)"
az extension add --name application-insights --only-show-errors > /dev/null 2>&1 || true
if ! az monitor app-insights component show --app "$APP_INSIGHTS" -g "$RESOURCE_GROUP" > /dev/null 2>&1; then
  az monitor app-insights component create \
    --app "$APP_INSIGHTS" --location "$LOCATION" --resource-group "$RESOURCE_GROUP" \
    --workspace "$WORKSPACE_ID" --output none
fi
APPINSIGHTS_CONNECTION="$(az monitor app-insights component show \
  --app "$APP_INSIGHTS" -g "$RESOURCE_GROUP" --query connectionString -o tsv)"
echo "  ${APP_INSIGHTS} ready"

step "Function App (Consumption, Linux, Python 3.12)"
if ! az functionapp show -n "$FUNCTION_APP" -g "$RESOURCE_GROUP" > /dev/null 2>&1; then
  az functionapp create \
    --name "$FUNCTION_APP" --resource-group "$RESOURCE_GROUP" \
    --storage-account "$STORAGE_ACCOUNT" --consumption-plan-location "$LOCATION" \
    --runtime python --runtime-version 3.12 --functions-version 4 --os-type Linux \
    --app-insights "$APP_INSIGHTS" --output none
fi
az functionapp config appsettings set -n "$FUNCTION_APP" -g "$RESOURCE_GROUP" --settings \
  "DATABASE_URL=${DATABASE_URL}" \
  "AZURE_STORAGE_CONNECTION_STRING=${STORAGE_CONNECTION}" \
  "BLOB_CONTAINER=${BLOB_CONTAINER}" \
  "APPLICATIONINSIGHTS_CONNECTION_STRING=${APPINSIGHTS_CONNECTION}" \
  "ENVIRONMENT=production" --output none
echo "  ${FUNCTION_APP} ready"

step "Container Apps environment"
az extension add --name containerapp --upgrade --only-show-errors > /dev/null 2>&1 || true
az provider register --namespace Microsoft.App --wait > /dev/null 2>&1 || true
if ! az containerapp env show -n "$CONTAINERAPP_ENV" -g "$RESOURCE_GROUP" > /dev/null 2>&1; then
  # Student subscriptions are limited to ONE Container Apps environment.
  az containerapp env create \
    --name "$CONTAINERAPP_ENV" --resource-group "$RESOURCE_GROUP" \
    --location "$LOCATION" --logs-workspace-id "$(az monitor log-analytics workspace show \
      -n "$LOG_WORKSPACE" -g "$RESOURCE_GROUP" --query customerId -o tsv)" \
    --logs-workspace-key "$(az monitor log-analytics workspace get-shared-keys \
      -n "$LOG_WORKSPACE" -g "$RESOURCE_GROUP" --query primarySharedKey -o tsv)" \
    --output none
fi

step "Container App"
if ! az containerapp show -n "$CONTAINER_APP" -g "$RESOURCE_GROUP" > /dev/null 2>&1; then
  # Created with a placeholder image; CI replaces it with the real one, pinned
  # to a commit SHA, on the next push to main.
  az containerapp create \
    --name "$CONTAINER_APP" --resource-group "$RESOURCE_GROUP" \
    --environment "$CONTAINERAPP_ENV" --image "$IMAGE" \
    --target-port 8000 --ingress external \
    --min-replicas 0 --max-replicas 2 --cpu 0.5 --memory 1.0Gi \
    --output none
fi
az containerapp secret set -n "$CONTAINER_APP" -g "$RESOURCE_GROUP" --secrets \
  "database-url=${DATABASE_URL}" \
  "storage-connection=${STORAGE_CONNECTION}" \
  "appinsights-connection=${APPINSIGHTS_CONNECTION}" --output none
az containerapp update -n "$CONTAINER_APP" -g "$RESOURCE_GROUP" --set-env-vars \
  "DATABASE_URL=secretref:database-url" \
  "AZURE_STORAGE_CONNECTION_STRING=secretref:storage-connection" \
  "APPLICATIONINSIGHTS_CONNECTION_STRING=secretref:appinsights-connection" \
  "BLOB_CONTAINER=${BLOB_CONTAINER}" \
  "ENVIRONMENT=production" --output none

FQDN="$(az containerapp show -n "$CONTAINER_APP" -g "$RESOURCE_GROUP" \
  --query properties.configuration.ingress.fqdn -o tsv)"

step "Done"
cat <<EOF

  API            https://${FQDN}
  Function App   ${FUNCTION_APP}
  SQL server     ${SQL_SERVER}.database.windows.net
  Storage        ${STORAGE_ACCOUNT}

  NEXT, in order:

  1. Prove the driver works before building anything on top of it:

       export DATABASE_URL='${DATABASE_URL}'
       python scripts/smoke_azure_sql.py

  2. Seed the warehouse:

       export AZURE_STORAGE_CONNECTION_STRING='<from: az storage account show-connection-string>'
       python scripts/seed_demo.py

  3. Create a deploy identity and add it to GitHub as AZURE_CREDENTIALS:

       az ad sp create-for-rbac --name beacon-deploy --role contributor \\
         --scopes /subscriptions/\$(az account show --query id -o tsv)/resourceGroups/${RESOURCE_GROUP} \\
         --sdk-auth

     gh secret set AZURE_CREDENTIALS < the JSON it prints
     gh secret set DOCKERHUB_USERNAME
     gh secret set DOCKERHUB_TOKEN

  4. Push to main. CI builds, pushes, and deploys.

  WHEN YOU ARE DONE WITH THIS PROJECT:  ./scripts/teardown.sh

EOF
