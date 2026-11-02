# AWS deployment for insurance-policy-rag: Bedrock (Claude) permissions, RDS PostgreSQL with the
# pgvector extension, credentials in Secrets Manager, and an IAM role for the application task.
#
# Checked by the CI `terraform` job (fmt -check, init -backend=false, validate). Not validated
# locally (terraform was not installed when written). NEVER applied from this repository.
# Usage (your own account):  terraform init && terraform plan -var="prefix=iprdemo"

terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }
}

provider "aws" {
  region = var.region
}

variable "prefix" {
  type    = string
  default = "iprag"
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "bedrock_model_id" {
  description = "Bedrock model the app may invoke (IPR passes it as BEDROCK_MODEL_ID)."
  type        = string
  default     = "anthropic.claude-sonnet-5-5"
}

variable "db_instance_class" {
  type    = string
  default = "db.t4g.medium"
}

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

data "aws_caller_identity" "current" {}

# ---------------------------------------------------------------------------------------------
# Secrets Manager: database credentials
# ---------------------------------------------------------------------------------------------
resource "random_password" "db" {
  length  = 32
  special = false
}

resource "aws_secretsmanager_secret" "db" {
  name                    = "${var.prefix}/pgvector"
  recovery_window_in_days = 7
}

resource "aws_secretsmanager_secret_version" "db" {
  secret_id = aws_secretsmanager_secret.db.id
  secret_string = jsonencode({
    username = "rag"
    password = random_password.db.result
    host     = aws_db_instance.pg.address
    port     = 5432
    dbname   = "policies"
  })
}

# ---------------------------------------------------------------------------------------------
# RDS PostgreSQL 16 (pgvector is available as an extension: CREATE EXTENSION vector)
# ---------------------------------------------------------------------------------------------
resource "aws_security_group" "db" {
  name        = "${var.prefix}-db"
  description = "PostgreSQL access from the application security group only"
  vpc_id      = data.aws_vpc.default.id
}

resource "aws_security_group" "app" {
  name        = "${var.prefix}-app"
  description = "Application tasks"
  vpc_id      = data.aws_vpc.default.id

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_vpc_security_group_ingress_rule" "db_from_app" {
  security_group_id            = aws_security_group.db.id
  referenced_security_group_id = aws_security_group.app.id
  from_port                    = 5432
  to_port                      = 5432
  ip_protocol                  = "tcp"
}

resource "aws_db_subnet_group" "pg" {
  name       = "${var.prefix}-pg"
  subnet_ids = data.aws_subnets.default.ids
}

resource "aws_db_instance" "pg" {
  identifier                   = "${var.prefix}-pg"
  engine                       = "postgres"
  engine_version               = "16"
  instance_class               = var.db_instance_class
  allocated_storage            = 20
  storage_encrypted            = true
  db_name                      = "policies"
  username                     = "rag"
  password                     = random_password.db.result
  db_subnet_group_name         = aws_db_subnet_group.pg.name
  vpc_security_group_ids       = [aws_security_group.db.id]
  publicly_accessible          = false
  backup_retention_period      = 7
  deletion_protection          = true
  skip_final_snapshot          = false
  final_snapshot_identifier    = "${var.prefix}-pg-final"
  performance_insights_enabled = true
}

# ---------------------------------------------------------------------------------------------
# IAM: application role (e.g. ECS task role) — Bedrock invoke + read the DB secret
# ---------------------------------------------------------------------------------------------
data "aws_iam_policy_document" "assume_ecs" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "app" {
  name               = "${var.prefix}-app"
  assume_role_policy = data.aws_iam_policy_document.assume_ecs.json
}

data "aws_iam_policy_document" "app" {
  statement {
    sid = "InvokeClaudeOnBedrock"
    actions = [
      "bedrock:InvokeModel",
      "bedrock:InvokeModelWithResponseStream",
    ]
    resources = [
      "arn:aws:bedrock:${var.region}::foundation-model/${var.bedrock_model_id}",
      "arn:aws:bedrock:*:${data.aws_caller_identity.current.account_id}:inference-profile/*",
    ]
  }
  statement {
    sid       = "ReadDatabaseSecret"
    actions   = ["secretsmanager:GetSecretValue"]
    resources = [aws_secretsmanager_secret.db.arn]
  }
}

resource "aws_iam_role_policy" "app" {
  name   = "${var.prefix}-app"
  role   = aws_iam_role.app.id
  policy = data.aws_iam_policy_document.app.json
}

output "db_endpoint" {
  value = aws_db_instance.pg.address
}

output "db_secret_arn" {
  value = aws_secretsmanager_secret.db.arn
}

output "app_role_arn" {
  value = aws_iam_role.app.arn
}
