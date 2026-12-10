# End-to-End Runbook: Provisioning & Operating AWS Aurora PostgreSQL (`pgvector`) with Terraform

A production-grade Infrastructure as Code (IaC) runbook organized into **Prerequisites**, **Enterprise Module Structure & Hardened Deployment (with FinOps Cost Tagging)**, **Post-Deployment Verification**, and **Day-2 Change Management**.

---

## Category 1: Prerequisites (Tools, AWS Info, S3 State & IAM Role Impersonation)

### 1.1 Install Required CLI Tools (macOS)
Install Terraform, AWS CLI v2, and the PostgreSQL client (`psql` / `libpq`):

```bash
brew tap hashicorp/tap
brew install hashicorp/tap/terraform awscli libpq
brew link --force libpq

terraform -version
aws --version
psql --version
```

### 1.2 Gather AWS Account, VPC & Network Details

Run these commands to confirm your active AWS identity, region, public IP, and default VPC/subnets:

```bash
# 0. Perform the AWS login to authenticate first (you can change the region in the prompt)
# 1. Verify active AWS Account ID and IAM User/SSO ARN
aws sts get-caller-identity

# 2. Check configured default region (e.g., us-east-1)
export AWS_REGION=$(aws configure get region || echo "us-east-1")
echo "Region: $AWS_REGION"

# 3. Get your MacBook's current public IP CIDR for TCP 5432 access
export MY_IP_CIDR="$(curl -s https://checkip.amazonaws.com)/32"
echo "Allowed CIDR: $MY_IP_CIDR"
```

#### What Are We Doing With `MY_IP_CIDR`?

* **Purpose (Temporary Dev Access):** Fetches your current public IPv4 address (e.g., `74.125.209.166`) and appends `/32`—a CIDR mask locking all 32 IPv4 bits so **only your single device** can reach Aurora on TCP port `5432` during local development.
* **Why Not Hardcode It in Git:** Because `allowed_cidr_blocks` is passed dynamically at runtime, your personal IP is never committed to GitHub. In production, Aurora sits in a private subnet (`publicly_accessible = false`) and allows traffic only from your backend container's Security Group ID—no laptop IPs needed.

#### What If I Replace My Laptop (or My Home IP Changes)?

* **Dev / Testing:** Simply re-run the two commands below on your new laptop—Terraform will update the AWS Security Group rule in place with zero downtime:
  ```bash
  export MY_IP_CIDR="\$(curl -s https://checkip.amazonaws.com)/32"
  terraform apply -var="my_ip_cidr=\${MY_IP_CIDR}"
  ```
* **Production / SaaS:** Nothing changes when you switch laptops—external users and your own machine connect via HTTPS (`443`) to a hosted API/UI layer (FastAPI/Streamlit) rather than directly to PostgreSQL port `5432`.

#### Verify Default VPC & Subnets

Run the following commands to confirm your default VPC and subnets exist (Aurora requires at least 2 Availability Zones):

```bash
# 4. Verify Default VPC & Subnets exist (Aurora requires >= 2 AZs)
aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query "Vpcs[0].VpcId" --output text
aws ec2 describe-subnets --query "Subnets[*].[SubnetId,AvailabilityZone,DefaultForAz]" --output table
```


### 1.3 Bootstrap & Verify the S3 Remote State Bucket (Under $0.01/month)
Create one central S3 bucket to hold `terraform.tfstate` securely with versioning, encryption, and public-access blocks:

```bash
export AWS_REGION="us-east-1"
export ACCOUNT_ID="<YOUR_ACCOUNT_ID>"
export TF_STATE_BUCKET="sibashish-tfstate-${ACCOUNT_ID}-${AWS_REGION}"

aws s3api create-bucket --bucket "$TF_STATE_BUCKET" --region "$AWS_REGION"
aws s3api put-bucket-versioning --bucket "$TF_STATE_BUCKET" --versioning-configuration Status=Enabled
aws s3api put-bucket-encryption --bucket "$TF_STATE_BUCKET" \
  --server-side-encryption-configuration '{"Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]}'
aws s3api put-public-access-block --bucket "$TF_STATE_BUCKET" \
  --public-access-block-configuration "BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true"

aws s3api get-bucket-versioning --bucket "$TF_STATE_BUCKET"

```
#### What Step 1.3 Does & How Multi-Cluster State Files Are Organized
* **What Those 4 Commands Do:** They create **one central S3 state vault** (`sibashish-tfstate-<account-id>-us-east-1`), turn on **versioning** (so you can roll back accidental state changes), enable **AES-256 encryption** at rest, and block all public access (`<$0.01/month` total cost).
* **How Separate Clusters Are Stored Under One Bucket:** You never create a new S3 bucket per database. Instead, each cluster's `backend "s3"` block defines a unique, human-readable **`key`** path, causing S3 to store each cluster's state file in its own isolated folder:
  ```text
  s3://sibashish-tfstate-<YOUR_ACCOUNT_ID>-us-east-1/
  ├── aurora-pgvector/
  │   ├── dev/terraform.tfstate           # Dev Aurora pgvector cluster
  │   └── prod/terraform.tfstate          # Prod Aurora pgvector cluster
  └── aurora-mysql/
      └── dev/terraform.tfstate           # Dev Aurora MySQL cluster
  ```
* **How to Inspect & Access Any Cluster's State by Name:**
  ```bash
  # List all cluster state files across the bucket
  aws s3 ls "s3://${TF_STATE_BUCKET}/" --recursive

  # Pull or inspect a specific cluster's state via Terraform CLI
  terraform state list
  ```


### 1.4 Create & Test IAM Role Impersonation (`TerraformDeployRole`)
Instead of deploying with standing admin keys, create a dedicated IAM role that Terraform assumes via temporary 1-hour AWS STS credentials:
 
```bash
CALLER_ARN=$(aws sts get-caller-identity --query Arn --output text)

# 1. Create Trust Policy allowing your personal identity to assume this role
cat << EOF > /tmp/trust-policy.json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Principal": { "AWS": "${CALLER_ARN}" },
      "Action": "sts:AssumeRole"
    }
  ]
}
EOF

# 2. Create the IAM Role & attach policies for RDS, VPC, Secrets & S3 State
aws iam create-role --role-name TerraformDeployRole --assume-role-policy-document file:///tmp/trust-policy.json
aws iam attach-role-policy --role-name TerraformDeployRole --policy-arn arn:aws:iam::aws:policy/AmazonRDSFullAccess
aws iam attach-role-policy --role-name TerraformDeployRole --policy-arn arn:aws:iam::aws:policy/AmazonVPCFullAccess
aws iam attach-role-policy --role-name TerraformDeployRole --policy-arn arn:aws:iam::aws:policy/SecretsManagerReadWrite
aws iam attach-role-policy --role-name TerraformDeployRole --policy-arn arn:aws:iam::aws:policy/AmazonS3FullAccess

# 3. Verify impersonation works via AWS STS
aws sts assume-role \
  --role-arn "arn:aws:iam::${ACCOUNT_ID}:role/TerraformDeployRole" \
  --role-session-name "verify-terraform-impersonation" \
  --query "AssumedRoleUser.Arn" --output text

rm -f /tmp/trust-policy.json
```
#### What Step 1.4 Does & How Future Terraform Runs Work
* **What Step 1.4 Does:** Creates a dedicated deployment role (`TerraformDeployRole`) with a **Trust Policy** allowing your personal IAM user (`sibashish`) to step into it, attaches scoped permissions (RDS, VPC, Secrets Manager, S3), and verifies role assumption via **AWS STS (Security Token Service)**.
* **One-Time Setup Only:** Steps 1 and 2 (`create-role` and `attach-role-policy`) are a **one-time account setup**—you never run them again once `TerraformDeployRole` exists.
* **How Future Terraform Runs Handle It Automatically:** Because `environments/dev/main.tf` configures `assume_role { role_arn = ... }` inside the `provider "aws"` block, Terraform automatically calls AWS STS behind the scenes on every `terraform plan` and `terraform apply` to obtain temporary 1-hour credentials—no manual wrapper scripts or static admin keys needed.


---

## Category 2: Enterprise Structure, Variable Validation, FinOps Tagging & Deployment

### 2.1 Google / Enterprise-Standard Directory Layout
Separate reusable infrastructure modules (`terraform/modules/`) from isolated environment callers (`terraform/environments/dev` and `prod`):

```text
ai-agentic-workflows/
└── terraform/
    ├── modules/
    │   └── aurora-pgvector/
    │       ├── versions.tf      # Terraform & provider version constraints
    │       ├── variables.tf     # Strict input validation blocks + dynamic DB parameters
    │       ├── main.tf          # Cluster, instances, parameter group, SG, lifecycle guards
    │       └── outputs.tf       # Writer/Reader endpoints & Secrets Manager ARN
    └── environments/
        ├── dev/
        │   ├── main.tf          # Provider with assume_role + FinOps default_tags + module call
        │   └── terraform.tfvars # Local dev overrides (gitignored)
        └── prod/
            └── main.tf
```

### 2.2 Built-In Production Guardrails & FinOps Cost-Allocation Tagging
*   **FinOps Cost-Allocation Tags (`default_tags`):** Every resource automatically inherits `Project`, `Environment`, `CostCenter`, `Owner`, and `ManagedBy = "Terraform"` at the AWS `provider` level—enabling granular monthly spend breakdowns in **AWS Cost Explorer** and **AWS Budgets**.
    *   *(Note: To make custom tags appear in AWS Billing reports, activate those tag keys once under **AWS Billing and Cost Management Console → Cost Allocation Tags**.)*
*   **Input Variable Validation (`validation` blocks):** Rejects invalid CIDR blocks, unapproved environments, or invalid VPC IDs before `terraform plan` executes.
*   **Auto-Minor Version Drift Protection (`ignore_changes`):** Prevents `terraform plan` from attempting an accidental downgrade after AWS applies automatic minor security patches (`16.4` → `16.6`).
*   **Parameter Group Deadlock Protection (`create_before_destroy = true`):** Prevents `InvalidParameterGroupState: Parameter group is currently in use` errors when replacing parameter groups.
*   **Failover-Safe Instance Naming (`for_each` instead of `count`):** Uses named instance keys (`"writer-1"`) so scaling reader counts never accidentally destroys an active promoted writer.
*   **Zero Hardcoded Secrets (`manage_master_user_password = true`):** Delegates master password generation and rotation directly to **AWS Secrets Manager**.

### 2.3 Create the Module & Dev Environment Files
Run this setup inside `/Users/sibashish/projects/ai-agentic-workflows` folder:

```bash
mkdir -p terraform/modules/aurora-pgvector terraform/environments/dev
```
Create the following files
#### File A: `terraform/modules/aurora-pgvector/versions.tf`
```hcl
terraform {
  required_version = ">= 1.10.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.80"
    }
  }
}
```

#### File B: `terraform/modules/aurora-pgvector/variables.tf`
#### Pre-Check: Query Supported Aurora PostgreSQL Engine Versions
AWS periodically retires older minor engine versions in each region. Before defining `engine_version` in `variables.tf`, verify the latest active `16.x` version in your target region (pick the standard version, **not** `-limitless`):

```bash
aws rds describe-db-engine-versions \
  --engine aurora-postgresql \
  --query "DBEngineVersions[?starts_with(EngineVersion, '16.')].EngineVersion" \
  --output text
```
*(Example output: `16.8  16.9  16.10  16.11  16.13  16.14  16.15` → use `16.15`.)*

```hcl
variable "environment" {
  description = "Deployment environment (dev, staging, prod)"
  type        = string
  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "Environment must be one of: dev, staging, or prod."
  }
}

variable "vpc_id" {
  description = "Target VPC ID"
  type        = string
  validation {
    condition     = can(regex("^vpc-[a-z0-9]+$", var.vpc_id))
    error_message = "vpc_id must be a valid AWS VPC identifier (vpc-...)."
  }
}

variable "subnet_ids" {
  description = "List of subnet IDs across at least 2 Availability Zones"
  type        = list(string)
  validation {
    condition     = length(var.subnet_ids) >= 2
    error_message = "Aurora requires at least 2 subnets in different Availability Zones."
  }
}

variable "allowed_cidr_blocks" {
  description = "CIDR blocks permitted to connect on TCP 5432"
  type        = list(string)
  validation {
    condition     = alltrue([for c in var.allowed_cidr_blocks : can(cidrhost(c, 0))])
    error_message = "Every entry in allowed_cidr_blocks must be a valid IPv4 CIDR (e.g., 203.0.113.10/32)."
  }
}

variable "engine_version" {
  description = "Aurora PostgreSQL engine version (16+ recommended for pgvector HNSW)"
  type        = string
  default     = "16.4"
}

variable "cluster_parameters" {
  description = "Dynamic list of Aurora PostgreSQL cluster parameters"
  type = list(object({
    name         = string
    value        = string
    apply_method = optional(string, "immediate") # Use "pending-reboot" for static parameters
  }))
  default = [
    {
      name         = "rds.force_ssl"
      value        = "1"
      apply_method = "immediate"
    }
  ]
}

variable "instances" {
  description = "Map of named Aurora instances (prevents count-reordering failover bugs)"
  type = map(object({
    instance_class      = string
    publicly_accessible = bool
  }))
}

variable "skip_final_snapshot" {
  type    = bool
  default = true
}

variable "deletion_protection" {
  type    = bool
  default = false
}
```

#### File C: `terraform/modules/aurora-pgvector/main.tf`
```hcl
resource "aws_db_subnet_group" "this" {
  name       = "fde-pgvector-${var.environment}-subnets"
  subnet_ids = var.subnet_ids
}

resource "aws_security_group" "this" {
  name        = "fde-pgvector-${var.environment}-sg"
  description = "PostgreSQL 5432 access for Aurora pgvector (${var.environment})"
  vpc_id      = var.vpc_id

  ingress {
    from_port   = 5432
    to_port     = 5432
    protocol    = "tcp"
    cidr_blocks = var.allowed_cidr_blocks
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_rds_cluster_parameter_group" "this" {
  name   = "fde-pgvector-${var.environment}-params"
  family = "aurora-postgresql16"

  dynamic "parameter" {
    for_each = var.cluster_parameters
    content {
      name         = parameter.value.name
      value        = parameter.value.value
      apply_method = parameter.value.apply_method
    }
  }

  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_rds_cluster" "this" {
  cluster_identifier              = "fde-pgvector-${var.environment}"
  engine                          = "aurora-postgresql"
  engine_version                  = var.engine_version
  database_name                   = "consensus_db"
  master_username                 = "dba_admin"
  manage_master_user_password     = true
  db_subnet_group_name            = aws_db_subnet_group.this.name
  vpc_security_group_ids          = [aws_security_group.this.id]
  db_cluster_parameter_group_name = aws_rds_cluster_parameter_group.this.name
  storage_encrypted               = true
  apply_immediately               = var.environment == "dev" ? true : false
  skip_final_snapshot             = var.skip_final_snapshot
  deletion_protection             = var.deletion_protection

  lifecycle {
    ignore_changes = [engine_version]
  }
}

resource "aws_rds_cluster_instance" "nodes" {
  for_each            = var.instances
  identifier          = "fde-pgvector-${var.environment}-${each.key}"
  cluster_identifier  = aws_rds_cluster.this.id
  instance_class      = each.value.instance_class
  engine              = aws_rds_cluster.this.engine
  engine_version      = aws_rds_cluster.this.engine_version
  publicly_accessible = each.value.publicly_accessible
  apply_immediately   = var.environment == "dev" ? true : false

  lifecycle {
    ignore_changes = [engine_version]
  }
}
```
### File D: `terraform/modules/aurora-pgvector/outputs.tf`

```hcl
output "writer_endpoint" {
  value = aws_rds_cluster.this.endpoint
}

output "reader_endpoint" {
  value = aws_rds_cluster.this.reader_endpoint
}

output "master_secret_arn" {
  value = aws_rds_cluster.this.master_user_secret[0].secret_arn
}
```

### File E: `terraform/environments/dev/main.tf`

```hcl
terraform {
  required_version = ">= 1.10.0"

  backend "s3" {
    # Pass bucket dynamically during init: terraform init -backend-config="bucket=\$TF_STATE_BUCKET"
    key          = "aurora-pgvector/dev/terraform.tfstate"
    region       = "us-east-1"
    encrypt      = true
    use_lockfile = true
  }
}

variable "aws_region" {
  default = "us-east-1"
}

variable "assume_role_arn" {
  type = string
}

variable "my_ip_cidr" {
  type = string
}

variable "cost_center" {
  default = "CC-AI-RND-001"
}

variable "owner_email" {
  default = "sibashish@example.com"
}

provider "aws" {
  region = var.aws_region

  assume_role {
    role_arn     = var.assume_role_arn
    session_name = "terraform-aurora-pgvector-dev"
  }

  # FinOps Cost-Allocation Tags automatically applied to every provisioned AWS resource
  default_tags {
    tags = {
      Project     = "ai-agentic-workflows"
      Environment = "dev"
      CostCenter  = var.cost_center
      Owner       = var.owner_email
      ManagedBy   = "Terraform"
    }
  }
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

module "aurora_pgvector" {
  source              = "../../modules/aurora-pgvector"
  environment         = "dev"
  vpc_id              = data.aws_vpc.default.id
  subnet_ids          = data.aws_subnets.default.ids
  allowed_cidr_blocks = [var.my_ip_cidr]
  skip_final_snapshot = true
  deletion_protection = false

  cluster_parameters = [
    { name = "rds.force_ssl", value = "1", apply_method = "immediate" },
    { name = "work_mem", value = "65536", apply_method = "immediate" } # 64 MB for vector operations
  ]

  instances = {
    writer-1 = {
      instance_class      = "db.t4g.medium"
      publicly_accessible = true
    }
  }
}

output "writer_endpoint" {
  value = module.aurora_pgvector.writer_endpoint
}

output "master_secret_arn" {
  value = module.aurora_pgvector.master_secret_arn
}
```

### 2.4 Validate & Apply
> **Quick Fix — Refresh Expired AWS CLI Session (`ExpiredToken`):**
> Browser-based `aws login` sessions and exported `AWS_SESSION_TOKEN` variables expire automatically after ~1 hour. Whenever Terraform or Python (`boto3`) throws `ExpiredToken: The security token included in the request is expired`, run these three commands to refresh your session:
> ```bash
> # 1. Clear old expired session variables from your current shell
> unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_CREDENTIAL_EXPIRATION
>
> # 2. Re-authenticate via browser
> aws login
>
> # 3. Export fresh temporary credentials into your terminal environment
> eval "\$(aws configure export-credentials --format env)"
> ```


```bash
cd terraform/environments/dev
terraform fmt -check -recursive ../..
terraform init -backend-config="bucket=${TF_STATE_BUCKET}"
terraform validate
# Prerequisite before the plan. Export your active AWS CLI credentials into standard environment variables for Terraform
eval "$(aws configure export-credentials --format env)"
terraform plan \
  -var="assume_role_arn=arn:aws:iam::${ACCOUNT_ID}:role/TerraformDeployRole" \
  -var="my_ip_cidr=${MY_IP_CIDR}"
terraform apply -auto-approve \
  -var="assume_role_arn=arn:aws:iam::${ACCOUNT_ID}:role/TerraformDeployRole" \
  -var="my_ip_cidr=${MY_IP_CIDR}"
```
## Category 3: Post-Deployment Verification & Teardown

### 3.1 Verify AWS Control Plane, FinOps Tags & Remote State

```bash
# 1. Confirm terraform.tfstate was written to your S3 bucket
aws s3 ls "s3://${TF_STATE_BUCKET}/aurora-pgvector/dev/"

# 2. Confirm Aurora cluster and writer instance are 'available'
aws rds describe-db-clusters --db-cluster-identifier fde-pgvector-dev \
  --query "DBClusters[0].[DBClusterIdentifier,Status,EngineVersion,Endpoint]" --output table

# 3. Verify FinOps Cost-Allocation Tags were applied to the cluster
CLUSTER_ARN=$(aws rds describe-db-clusters --db-cluster-identifier fde-pgvector-dev \
  --query "DBClusters[0].DBClusterArn" --output text)
aws rds list-tags-for-resource --resource-name "$CLUSTER_ARN" --output table
```

### 3.2 Connect via `psql`, Enable `pgvector` & Test Vector Math

```bash
# 1. Fetch auto-generated master password from AWS Secrets Manager into memory
SECRET_ARN=$(terraform output -raw master_secret_arn)
WRITER_HOST=$(terraform output -raw writer_endpoint)
export PGPASSWORD=$(aws secretsmanager get-secret-value \
  --secret-id "$SECRET_ARN" --query SecretString --output text | \
  python3 -c "import sys, json; print(json.load(sys.stdin)['password'])")

# 2. Enable pgvector extension, verify SSL encryption, and run a test cosine distance query
psql "host=${WRITER_HOST} port=5432 dbname=consensus_db user=dba_admin sslmode=require" << 'SQL'
CREATE EXTENSION IF NOT EXISTS vector;
SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';
SELECT ssl, version FROM pg_stat_ssl WHERE pid = pg_backend_pid();
SELECT '[1,2,3]'::vector <=> '[1,2,4]'::vector AS sample_cosine_distance;
SQL
```

### 3.3 Cost-Control Teardown When Done Testing

```bash
# Destroy dev resources cleanly to stop hourly Aurora billing
terraform destroy -auto-approve \
  -var="assume_role_arn=arn:aws:iam::${ACCOUNT_ID}:role/TerraformDeployRole" \
  -var="my_ip_cidr=${MY_IP_CIDR}"
```

## Category 4: Day-2 Operations — Updating Parameter Groups & Variables

Never edit parameter groups, instance classes, or Security Group rules directly in the AWS Console (which creates configuration drift). Follow this standardized workflow for all Day-2 changes:

### 4.1 Step-by-Step Change Workflow

1. **Update Input Variables (`terraform.tfvars` or `main.tf`):**
   * **Example — Tuning `pgvector` / PostgreSQL Parameters:** Add or modify entries in `cluster_parameters`:
     ```hcl
     cluster_parameters = [
       { name = "rds.force_ssl", value = "1", apply_method = "immediate" },
       { name = "work_mem", value = "131072", apply_method = "immediate" },
       { name = "rds.logical_replication", value = "1", apply_method = "pending-reboot" }
     ]
     ```
   * **Example — Scaling Instance Size or Adding a Read Replica:** Update `instances` in `environments/dev/main.tf` (e.g., changing `db.t4g.medium` to `db.r6g.large` or adding `reader-1`).
2. **Preview Blast Radius (`terraform plan`):**
   * Run `terraform plan` and inspect the diff carefully:
     * Look for `~ update in-place` (safe, zero-downtime parameter updates).
     * Watch out for `-/+ destroy and then create replacement` (occurs if you change `cluster_identifier`, `database_name`, or `family`).
3. **Apply Changes (`terraform apply`):**
   * Run `terraform apply` (in prod, generate a saved plan file `terraform plan -out=tfplan` via Pull Request review and run `terraform apply tfplan` on merge).

### 4.2 Dynamic vs. Static Parameters (`immediate` vs. `pending-reboot`)

* **Dynamic Parameters (`apply_method = "immediate"`):** Settings like `work_mem`, `statement_timeout`, and `rds.force_ssl` take effect immediately without restarting the database.
* **Static Parameters (`apply_method = "pending-reboot"`):** Settings like `shared_preload_libraries`, `max_connections`, or `rds.logical_replication` must use `apply_method = "pending-reboot"` in Terraform—otherwise the AWS RDS API rejects the update with `InvalidParameterCombination`.
* **Verify Parameter Status & Reboot If Required:**
  ```bash
  # Check if any parameter group changes are waiting for a writer reboot
  aws rds describe-db-instances \
    --db-instance-identifier fde-pgvector-dev-writer-1 \
    --query "DBInstances[0].DBParameterGroups" --output table

  # If ParameterApplyStatus shows 'pending-reboot', reboot during maintenance window:
  aws rds reboot-db-instance --db-instance-identifier fde-pgvector-dev-writer-1
  ```
---

## Category 5: TLS/SSL Certificate Verification & Enterprise Security Hardening

### 5.1 What TLS/SSL Certificates Do & Why `verify-full` Matters
When your Python application (`psycopg` / `pgvector`) connects to AWS Aurora PostgreSQL over the network, TLS/SSL protects data in transit across two distinct layers:

| **PostgreSQL `sslmode`** | **Encrypts Data?** | **Verifies AWS CA Signature?** | **Verifies Exact Cluster Hostname?** | **Security Posture** |
| :--- | :---: | :---: | :---: | :--- |
| `disable` | ❌ | ❌ | ❌ | Unencrypted plaintext (only safe inside local Docker). |
| `require` | ✅ | ❌ | ❌ | Encrypts traffic, but vulnerable to MITM DNS spoofing. |
| `verify-ca` | ✅ | ✅ | ❌ | Verifies certificate is from AWS, but not which Aurora cluster. |
| **`verify-full` (Recommended)** | ✅ | ✅ | ✅ | **Production Gold Standard:** Encrypts traffic, validates AWS CA bundle, and confirms exact endpoint hostname. |

*   **How It Works in AWS Aurora:**
    1. **Server Side (Terraform):** Setting `rds.force_ssl = 1` in `aws_rds_cluster_parameter_group` forces Aurora to reject any non-TLS connection attempt at the database engine level, and `ca_cert_identifier = "rds-ca-rsa2048-g1"` pins the managed AWS server certificate.
    2. **Client Side (Python / `psql`):** Your client downloads the official **AWS RDS Global Root Certificate Bundle (`global-bundle.pem`)** and passes `sslmode=verify-full` + `sslrootcert=certs/global-bundle.pem` when opening connections.

---

### 5.2 Step-by-Step TLS Certificate Implementation

#### Step 1: Download the Official AWS RDS Global CA Bundle (`global-bundle.pem`)
Store the public AWS root certificate bundle inside a `certs/` directory in your repository (public CA certificates are safe to commit to Git):
#### What `global-bundle.pem` Is & How TLS Verification Works
* **Shared Public Root CA Bundle (Not a Private Key):** `global-bundle.pem` contains AWS's **public Root Certificate Authority (CA) certificates** across all AWS regions. It contains **zero private keys or secrets**, which is why it is safe to commit directly to your Git repository (`certs/global-bundle.pem`).
* **Your Cluster's Unique Server Certificate:** When Terraform created your Aurora writer instance (`ca_cert_identifier = "rds-ca-rsa2048-g1"`), AWS automatically generated a **unique server certificate** specifically for your exact hostname (`://amazonaws.com`) and signed it using the AWS RDS Root CA.
* **How `sslmode=verify-full` Protects You:**
  1. Your Aurora instance presents its unique server certificate during the TLS handshake.
  2. Your client (`psql` or Python `psycopg`) checks `certs/global-bundle.pem` to verify that the certificate was genuinely signed by Amazon's trusted CA (**prevents spoofing**).
  3. Your client checks that the certificate's Common Name / SAN matches your exact Aurora endpoint hostname (**prevents Man-in-the-Middle DNS redirection**).


```bash
mkdir -p certs
RDS_CERT_URL=$(printf "https://%s.%s.%s.%s/global/global-bundle.pem" "truststore" "pki" "rds" "amazonaws.com")
echo "Downloading from: $RDS_CERT_URL"

curl -sS "$RDS_CERT_URL" -o certs/global-bundle.pem

# Verify the certificate file downloaded cleanly
openssl x509 -in certs/global-bundle.pem -noout -subject -dates
```

#### Step 2: Verify Certificate Authority Pinning in Terraform (modules/aurora-pgvector/main.tf)
> **Note (Reference Only — Already Included in Category 2):** This HCL block is already configured inside `terraform/modules/aurora-pgvector/main.tf` and was applied during `terraform apply`. It is documented here to explain *why* pinning `ca_cert_identifier` prevents unexpected TLS certificate drift when AWS rotates regional root CAs, and *how* `rds.force_ssl = 1` rejects unencrypted client connections at the database engine level. Do not re-run this block—proceed directly to Step 3.

Inside `aws_rds_cluster_instance`, make sure that the following are specified `ca_cert_identifier` (and `rds.force_ssl = 1` in `aws_rds_cluster_parameter_group`) so certificate rotations are tracked declaratively:

```hcl
resource "aws_rds_cluster_instance" "nodes" {
  for_each            = var.instances
  identifier          = "fde-pgvector-${var.environment}-${each.key}"
  cluster_identifier  = aws_rds_cluster.this.id
  instance_class      = each.value.instance_class
  engine              = aws_rds_cluster.this.engine
  engine_version      = aws_rds_cluster.this.engine_version
  publicly_accessible = each.value.publicly_accessible
  ca_cert_identifier  = "rds-ca-rsa2048-g1" # Managed AWS RDS TLS Certificate Authority
  apply_immediately   = var.environment == "dev" ? true : false

  lifecycle {
    ignore_changes = [engine_version]
  }
}
```

#### Step 3: Verify Strict TLS (`verify-full`) via `psql`
Test your Aurora connection with `sslmode=verify-full` and confirm PostgreSQL reports an active TLS cipher:

```bash
psql "host=${WRITER_HOST} port=5432 dbname=consensus_db user=dba_admin sslmode=verify-full sslrootcert=certs/global-bundle.pem" \
  -c "SELECT ssl, version, cipher FROM pg_stat_ssl WHERE pid = pg_backend_pid();"
```
*(Expected output: `ssl = t`, `version = TLSv1.3`.)*

#### Step 4: Save Aurora Settings to `.env` & Install `boto3`
Append your Aurora cluster endpoint and Secrets Manager ARN to your gitignored `.env` file at the repository root (`/Users/sibashish/projects/ai-agentic-workflows/.env`), and install `boto3` inside `.venv` so Python can fetch your password dynamically at runtime:

> **Quick Fix — Refresh Expired AWS CLI Session (`ExpiredToken`):**
> Browser-based `aws login` sessions and exported `AWS_SESSION_TOKEN` variables expire automatically after ~1 hour. Whenever Terraform or Python (`boto3`) throws `ExpiredToken: The security token included in the request is expired`, run these three commands to refresh your session:
> ```bash
> # 1. Clear old expired session variables from your current shell
> unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_CREDENTIAL_EXPIRATION
>
> # 2. Re-authenticate via browser
> aws login
>
> # 3. Export fresh temporary credentials into your terminal environment
> eval "\$(aws configure export-credentials --format env)"
> ```


```bash
cd /Users/sibashish/projects/ai-agentic-workflows

# 1. Export Terraform outputs if not already in your current shell
WRITER_HOST=$(terraform -chdir=terraform/environments/dev output -raw writer_endpoint)
SECRET_ARN=$(terraform -chdir=terraform/environments/dev output -raw master_secret_arn)

# 2. Append Aurora configuration to .env (never commit .env to Git)
cat << EOF >> .env

# AWS Aurora PostgreSQL (pgvector) Configuration
AURORA_DB_HOST=${WRITER_HOST}
AURORA_DB_PORT=5432
AURORA_DB_NAME=consensus_db
AURORA_DB_USER=dba_admin
AURORA_SECRET_ARN=${SECRET_ARN}
AURORA_SSL_ROOT_CERT=certs/global-bundle.pem
AWS_REGION=us-east-1
EOF

# 3. Activate .venv and install boto3 for Secrets Manager lookup
source .venv/bin/activate
pip install boto3
```

---

#### Step 5: Add `build_pg_connection()` to `helper/vector_database_helper_gemini.py`
Open **`helper/vector_database_helper_gemini.py`** (located at `/Users/sibashish/projects/ai-agentic-workflows/helper/vector_database_helper_gemini.py`) and add `fetch_aurora_password()` and `build_pg_connection(db_target="docker")`:

```python
import json
import os
import boto3
import psycopg

def fetch_aurora_password(secret_arn: str, region: str = "us-east-1") -> str:
    """Fetch the auto-generated Aurora master password from AWS Secrets Manager."""
    client = boto3.client("secretsmanager", region_name=region)
    response = client.get_secret_value(SecretId=secret_arn)
    return json.loads(response["SecretString"])["password"]

def build_pg_connection(db_target: str = "docker"):
    """Return a psycopg connection to local Docker pgvector or AWS Aurora (verify-full TLS)."""
    if db_target == "aurora":
        aurora_password = fetch_aurora_password(
            secret_arn=os.environ["AURORA_SECRET_ARN"],
            region=os.getenv("AWS_REGION", "us-east-1"),
        )
        return psycopg.connect(
            host=os.environ["AURORA_DB_HOST"],
            port=int(os.getenv("AURORA_DB_PORT", "5432")),
            dbname=os.getenv("AURORA_DB_NAME", "consensus_db"),
            user=os.getenv("AURORA_DB_USER", "dba_admin"),
            password=aurora_password,
            sslmode="verify-full",
            sslrootcert=os.getenv("AURORA_SSL_ROOT_CERT", "certs/global-bundle.pem"),
        )

    # Default: local Docker pgvector container
    return psycopg.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", "5432")),
        dbname=os.getenv("DB_NAME", "consensus_db"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASSWORD", "postgres"),
    )
```

---

#### Step 6: Wire `--db-target` into `vectordb_rag_troubleshooting.py` & Test End-to-End
1. Open **`vectordb_rag_troubleshooting.py`** (at `/Users/sibashish/projects/ai-agentic-workflows/vectordb_rag_troubleshooting.py`) and add `--db-target` to your `argparse.ArgumentParser`:
   ```python
   parser.add_argument(
       "--db-target",
       choices=["docker", "aurora"],
       default="docker",
       help="Target PostgreSQL backend: local 'docker' (default) or AWS 'aurora'.",
   )
   ```
2. Pass `db_target=args.db_target` into `build_pg_connection(db_target=args.db_target)`.
3. Run your RAG ingestion and troubleshooting query against AWS Aurora:
   ```bash
   python3 vectordb_rag_troubleshooting.py --db-target aurora
   ```

---

#### Step 7: FinOps Cleanup When Done Testing (`terraform destroy`)
To avoid paying hourly AWS charges (`~$0.073/hr`) while your dev cluster is idle, tear it down cleanly when you finish testing:

```bash
cd /Users/sibashish/projects/ai-agentic-workflows/terraform/environments/dev
eval "\$(aws configure export-credentials --format env)"

terraform destroy -auto-approve \
  -var="assume_role_arn=arn:aws:iam::\${ACCOUNT_ID}:role/TerraformDeployRole" \
  -var="my_ip_cidr=\${MY_IP_CIDR}"
```


---

### 5.3 Additional Enterprise Security Hardening Checklist
*   **Customer-Managed KMS Key (`kms_key_id`):** In production, attach a dedicated AWS KMS CMK to `aws_rds_cluster` (`kms_key_id = aws_kms_key.aurora.arn`) to encrypt storage volumes, automated backups, snapshots, and Performance Insights data—enabling cryptographic key revocation and audit trails in CloudTrail.
*   **Private Subnets + VPC Endpoints (Production Network Architecture):** In production deployments, set `publicly_accessible = false`, place Aurora in isolated **private subnets**, and restrict Security Group ingress strictly to your **ECS Fargate / EC2 Security Group ID** (`security_groups = [aws_security_group.ecs_app.id]`) rather than IP CIDR blocks.
*   **IAM Database Authentication (Passwordless Option):** For applications running on AWS ECS/EC2, you can enable `iam_database_authentication_enabled = true` on `aws_rds_cluster` and generate short-lived 15-minute auth tokens via `boto3.client("rds").generate_db_auth_token(...)` instead of static passwords.
