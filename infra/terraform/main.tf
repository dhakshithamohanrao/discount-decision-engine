# Azure Container Apps for the API and the dashboard, with a spending alert.
# Both apps scale to zero, so an idle demo costs next to nothing.

terraform {
  required_version = ">= 1.9"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 5.16"
    }
  }
}

provider "azurerm" {
  features {}
  subscription_id = var.subscription_id
}

locals {
  apps = {
    api = {
      port    = 8000
      health  = "/health"
      command = ["uvicorn", "engine.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
    }
    dashboard = {
      port   = 8501
      health = "/_stcore/health"
      command = [
        "streamlit", "run", "app/dashboard.py",
        "--server.port", "8501", "--server.address", "0.0.0.0", "--server.headless", "true",
      ]
    }
  }
}

resource "azurerm_resource_group" "engine" {
  name     = var.name
  location = var.location
}

# Created before anything that costs money.
resource "azurerm_consumption_budget_resource_group" "alert" {
  name              = "${var.name}-monthly"
  resource_group_id = azurerm_resource_group.engine.id
  amount            = var.monthly_budget
  time_grain        = "Monthly"

  time_period {
    start_date = var.budget_start
  }

  dynamic "notification" {
    for_each = { Actual = 50, Forecasted = 100 }
    content {
      enabled        = true
      threshold      = notification.value
      threshold_type = notification.key
      operator       = "GreaterThan"
      contact_emails = [var.alert_email]
    }
  }
}

resource "azurerm_log_analytics_workspace" "logs" {
  name                = "${var.name}-logs"
  location            = azurerm_resource_group.engine.location
  resource_group_name = azurerm_resource_group.engine.name
  sku                 = "PerGB2018"
  retention_in_days   = 30
  daily_quota_gb      = 0.5
  depends_on          = [azurerm_consumption_budget_resource_group.alert]
}

resource "azurerm_container_app_environment" "engine" {
  name                       = "${var.name}-env"
  location                   = azurerm_resource_group.engine.location
  resource_group_name        = azurerm_resource_group.engine.name
  logs_destination           = "log-analytics"
  log_analytics_workspace_id = azurerm_log_analytics_workspace.logs.id
}

resource "azurerm_container_app" "engine" {
  for_each                     = local.apps
  name                         = "${var.name}-${each.key}"
  container_app_environment_id = azurerm_container_app_environment.engine.id
  resource_group_name          = azurerm_resource_group.engine.name
  revision_mode                = "Multiple" # the old version stays ready for a rollback

  template {
    min_replicas = 0
    max_replicas = 1 # plans are stored inside the container, so there must be only one

    container {
      name    = each.key
      image   = var.image
      command = each.value.command
      cpu     = 1
      memory  = "2Gi"

      startup_probe {
        transport               = "HTTP"
        port                    = each.value.port
        path                    = each.value.health
        interval_seconds        = 10
        failure_count_threshold = 30
      }
    }
  }

  ingress {
    external_enabled = true
    target_port      = each.value.port
    transport        = "auto"

    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }

  # After the first apply, the deployment workflow owns the image and the traffic.
  lifecycle {
    ignore_changes = [template[0].container[0].image, template[0].revision_suffix, ingress[0].traffic_weight]
  }
}
