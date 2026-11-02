# Azure deployment for insurance-policy-rag: Azure OpenAI + Azure AI Search + Container Apps,
# secrets in Key Vault, app identity via a user-assigned managed identity.
#
# Checked by the CI `terraform` job (fmt -check, init -backend=false, validate). Not validated
# locally (terraform was not installed when written). NEVER applied from this repository.
# Usage (your own subscription):  terraform init && terraform plan -var="prefix=iprdemo"

terraform {
  required_version = ">= 1.6"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 4.0"
    }
  }
}

provider "azurerm" {
  features {}
}

variable "prefix" {
  description = "Short lowercase prefix for resource names."
  type        = string
  default     = "iprag"
}

variable "location" {
  type    = string
  default = "eastus2"
}

variable "openai_model_name" {
  description = "Azure OpenAI model to deploy."
  type        = string
  default     = "gpt-4o-mini"
}

variable "openai_model_version" {
  type    = string
  default = "2024-07-18"
}

variable "container_image" {
  description = "API image (built from docker-compose.yml's api service)."
  type        = string
  default     = "ghcr.io/example/insurance-policy-rag:latest"
}

data "azurerm_client_config" "current" {}

resource "azurerm_resource_group" "rg" {
  name     = "${var.prefix}-rg"
  location = var.location
}

resource "azurerm_user_assigned_identity" "app" {
  name                = "${var.prefix}-app-id"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
}

# ---------------------------------------------------------------------------------------------
# Key Vault (secrets: OpenAI key, Search key)
# ---------------------------------------------------------------------------------------------
resource "azurerm_key_vault" "kv" {
  name                       = "${var.prefix}-kv"
  location                   = azurerm_resource_group.rg.location
  resource_group_name        = azurerm_resource_group.rg.name
  tenant_id                  = data.azurerm_client_config.current.tenant_id
  sku_name                   = "standard"
  purge_protection_enabled   = true
  soft_delete_retention_days = 30
}

# The identity running Terraform writes the secrets; the app identity can only read them.
resource "azurerm_key_vault_access_policy" "deployer" {
  key_vault_id       = azurerm_key_vault.kv.id
  tenant_id          = data.azurerm_client_config.current.tenant_id
  object_id          = data.azurerm_client_config.current.object_id
  secret_permissions = ["Get", "List", "Set", "Delete", "Purge", "Recover"]
}

resource "azurerm_key_vault_access_policy" "app" {
  key_vault_id       = azurerm_key_vault.kv.id
  tenant_id          = data.azurerm_client_config.current.tenant_id
  object_id          = azurerm_user_assigned_identity.app.principal_id
  secret_permissions = ["Get"]
}

# ---------------------------------------------------------------------------------------------
# Azure OpenAI
# ---------------------------------------------------------------------------------------------
resource "azurerm_cognitive_account" "openai" {
  name                  = "${var.prefix}-aoai"
  location              = azurerm_resource_group.rg.location
  resource_group_name   = azurerm_resource_group.rg.name
  kind                  = "OpenAI"
  sku_name              = "S0"
  custom_subdomain_name = "${var.prefix}-aoai"
}

resource "azurerm_cognitive_deployment" "chat" {
  name                 = "policy-rag-chat"
  cognitive_account_id = azurerm_cognitive_account.openai.id
  model {
    format  = "OpenAI"
    name    = var.openai_model_name
    version = var.openai_model_version
  }
  sku {
    name     = "Standard"
    capacity = 10
  }
}

resource "azurerm_key_vault_secret" "openai_key" {
  name         = "azure-openai-api-key"
  value        = azurerm_cognitive_account.openai.primary_access_key
  key_vault_id = azurerm_key_vault.kv.id
  depends_on   = [azurerm_key_vault_access_policy.deployer]
}

# ---------------------------------------------------------------------------------------------
# Azure AI Search (vector index created by the application / deployment pipeline)
# ---------------------------------------------------------------------------------------------
resource "azurerm_search_service" "search" {
  name                = "${var.prefix}-search"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  sku                 = "basic"
  replica_count       = 1
  partition_count     = 1
}

resource "azurerm_key_vault_secret" "search_key" {
  name         = "azure-search-api-key"
  value        = azurerm_search_service.search.primary_key
  key_vault_id = azurerm_key_vault.kv.id
  depends_on   = [azurerm_key_vault_access_policy.deployer]
}

# ---------------------------------------------------------------------------------------------
# Container Apps (FastAPI service)
# ---------------------------------------------------------------------------------------------
resource "azurerm_log_analytics_workspace" "logs" {
  name                = "${var.prefix}-logs"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  sku                 = "PerGB2018"
  retention_in_days   = 30
}

resource "azurerm_container_app_environment" "env" {
  name                       = "${var.prefix}-cae"
  location                   = azurerm_resource_group.rg.location
  resource_group_name        = azurerm_resource_group.rg.name
  log_analytics_workspace_id = azurerm_log_analytics_workspace.logs.id
}

resource "azurerm_container_app" "api" {
  name                         = "${var.prefix}-api"
  container_app_environment_id = azurerm_container_app_environment.env.id
  resource_group_name          = azurerm_resource_group.rg.name
  revision_mode                = "Single"

  identity {
    type         = "UserAssigned"
    identity_ids = [azurerm_user_assigned_identity.app.id]
  }

  secret {
    name                = "azure-openai-api-key"
    key_vault_secret_id = azurerm_key_vault_secret.openai_key.versionless_id
    identity            = azurerm_user_assigned_identity.app.id
  }

  secret {
    name                = "azure-search-api-key"
    key_vault_secret_id = azurerm_key_vault_secret.search_key.versionless_id
    identity            = azurerm_user_assigned_identity.app.id
  }

  template {
    min_replicas = 1
    max_replicas = 3
    container {
      name   = "api"
      image  = var.container_image
      cpu    = 0.5
      memory = "1Gi"

      env {
        name  = "IPR_PROVIDER"
        value = "azure_openai"
      }
      env {
        name  = "IPR_INDEX_BACKEND"
        value = "azure_search"
      }
      env {
        name  = "AZURE_OPENAI_ENDPOINT"
        value = azurerm_cognitive_account.openai.endpoint
      }
      env {
        name  = "AZURE_OPENAI_DEPLOYMENT"
        value = azurerm_cognitive_deployment.chat.name
      }
      env {
        name        = "AZURE_OPENAI_API_KEY"
        secret_name = "azure-openai-api-key"
      }
      env {
        name  = "AZURE_SEARCH_ENDPOINT"
        value = "https://${azurerm_search_service.search.name}.search.windows.net"
      }
      env {
        name        = "AZURE_SEARCH_API_KEY"
        secret_name = "azure-search-api-key"
      }
    }
  }

  ingress {
    external_enabled = true
    target_port      = 8000
    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }

  depends_on = [azurerm_key_vault_access_policy.app]
}

output "api_url" {
  value = "https://${azurerm_container_app.api.ingress[0].fqdn}"
}

output "openai_endpoint" {
  value = azurerm_cognitive_account.openai.endpoint
}
