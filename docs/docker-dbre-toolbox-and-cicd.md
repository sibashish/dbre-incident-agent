# Containerized DBRE Operations Toolbox, Bridge Networking & CI/CD Pipeline

> **Location:** `docs/docker-dbre-toolbox-and-cicd.md`

---

## 1. Architecture Overview

This guide extends our existing **PostgreSQL 17 + `pgvector` knowledge-base environment (`pgvector/pgvector:pg17`)**—which hosts our vectorized `kb_tickets` (historical Jira fixes) and `kb_documents` (domain playbooks with HNSW cosine and GIN full-text indexes)—by packaging a production-grade **Database Reliability Engineering (DBRE) Operations Container (`sibashish/dbre-toolbox`)** for multi-engine diagnostics, local bridge testing, cloud Kubernetes deployment, and automated multi-architecture CI/CD builds.

### What We Already Have vs. What This Guide Adds
* **Existing Vector Database Foundation (`pgvector/pgvector:pg17`):** Runs PostgreSQL 17 with the `pgvector` extension pre-installed, backing our Guardrailed RAG collections (`kb_tickets` and `kb_documents`) locally via Docker Compose (`postgres-pgvector`) and in AWS via Aurora PostgreSQL.
* **Custom DBRE Operations Image (`sibashish/dbre-toolbox`):** A hardened, non-root (`dbre`, UID `1000`) Debian Bookworm + Python 3.12 container bundling PostgreSQL clients (`psql`, `pg_dump`), MySQL/MariaDB clients (`mysql`, `mysqldump`), multi-architecture AWS CLI v2 (`arm64` + `amd64`), `boto3`, `psycopg[binary]`, `pymysql`, and the baked-in AWS RDS Global CA truststore (`/etc/ssl/certs/rds-global-bundle.pem`) enforcing `sslmode=verify-full`.
* **Kubernetes IRSA Zero-Secret Authentication (`://amazonaws.com`):** Annotates a Kubernetes `ServiceAccount` (`dbre-ops-sa`) with an AWS IAM role (`DBREOpsPodRole`) so Amazon EKS automatically injects short-lived OIDC web-identity tokens into the pod—allowing `boto3` and the AWS CLI to fetch database passwords dynamically from **AWS Secrets Manager** at runtime with zero static credentials or hardcoded `.env` secrets.

### End-to-End Implementation Steps
1. **Build & Smoke-Test `dbre-toolbox`:** Package multi-engine database CLI tools, AWS SDKs, RDS CA certificates, and `db_connect_check.py` into a non-root container image and verify all binaries and TLS checks locally.
2. **Orchestrate Bridge Networking With Docker Compose:** Connect `dbre-toolbox` and `postgres-pgvector` on an isolated user-defined `bridge` network (`dbre_net`) so operational tools resolve and query the database by service hostname (`-h postgres-pgvector`) without exposing internal traffic.
3. **Deploy to Kubernetes With Dynamic Manifest Rendering (`envsubst`):** Keep `${AWS_ACCOUNT_ID}`, `${AURORA_DB_HOST}`, and `${AURORA_SECRET_ARN}` placeholders safe in Git (`k8s/dbre-ops-pod.yaml`), substitute live values dynamically at deploy time, and verify Secrets Manager + Aurora `TLSv1.3` (`verify-full`) connectivity.
4. **Automate Multi-Arch Builds via GitHub Actions CI/CD:** Trigger automated QEMU + Buildx builds (`linux/amd64` and `linux/arm64`), container smoke tests, and Docker Hub pushes (`latest` + `sha-<commit>`) on every `main` branch update and weekly Monday security patch schedule.


* **What Is Bundled Inside `sibashish/dbre-toolbox`:**
  * PostgreSQL client tools (`psql`, `pg_dump`) & MySQL/MariaDB client tools (`mysql`, `mysqldump`)
  * Multi-architecture **AWS CLI v2** (`arm64` + `amd64`) + `jq`
  * Python 3.12 runtime with `boto3`, `psycopg[binary]`, and `pymysql`
  * Baked-in **AWS RDS Global CA Truststore** (`/etc/ssl/certs/rds-global-bundle.pem`) enforcing `sslmode=verify-full`
  * Non-root runtime user (`dbre`, UID `1000`)

---

## 2. Step-by-Step: Create the `dbre-toolbox` Image Files

### Step 2.1: Create the Secrets Manager + Aurora TLS Connectivity Verification Script
First create the necessary directories 
```bash
cd ~/projects/ai-agentic-workflows
mkdir -p docker/dbre-toolbox k8s
```
Save this as `docker/dbre-toolbox/db_connect_check.py`:

```python
import json
import os
import sys
import boto3
import psycopg


def main() -> None:
    secret_arn = os.getenv("AURORA_SECRET_ARN")
    host = os.getenv("AURORA_DB_HOST")
    dbname = os.getenv("AURORA_DB_NAME", "consensus_db")
    user = os.getenv("AURORA_DB_USER", "dba_admin")
    region = os.getenv("AWS_REGION", "us-east-1")

    if not secret_arn or not host:
        print("DBRE Toolbox ready. Set AURORA_SECRET_ARN and AURORA_DB_HOST to test live Aurora connectivity.")
        sys.exit(0)

    sm = boto3.client("secretsmanager", region_name=region)
    secret = json.loads(sm.get_secret_value(SecretId=secret_arn)["SecretString"])

    with psycopg.connect(
        host=host,
        port=int(os.getenv("AURORA_DB_PORT", "5432")),
        dbname=dbname,
        user=user,
        password=secret["password"],
        sslmode="verify-full",
        sslrootcert="/etc/ssl/certs/rds-global-bundle.pem",
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT version(), current_database(), ssl, version AS tls_version FROM pg_stat_ssl WHERE pid = pg_backend_pid();")
            print("Connected to Aurora:", cur.fetchone())


if __name__ == "__main__":
    main()
```

### Step 2.2: Create the Multi-Step `Dockerfile` (`docker/dbre-toolbox/Dockerfile`)
```dockerfile
FROM python:3.12.8-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PGSSLMODE=verify-full \
    PGSSLROOTCERT=/etc/ssl/certs/rds-global-bundle.pem

# 1. Install PostgreSQL client, MySQL/MariaDB client, curl, unzip, jq, and CA certs
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    unzip \
    postgresql-client \
    default-mysql-client \
    jq \
    && rm -rf /var/lib/apt/lists/*

# 2. Install AWS CLI v2 (supports both Apple Silicon arm64 and Cloud x86_64)
RUN ARCH=$(uname -m) && \
    curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-${ARCH}.zip" -o /tmp/awscliv2.zip && \
    unzip -q /tmp/awscliv2.zip -d /tmp && \
    /tmp/aws/install && \
    rm -rf /tmp/aws /tmp/awscliv2.zip

# 3. Install Python AWS & database drivers
RUN pip install --no-cache-dir \
    boto3 \
    "psycopg[binary]" \
    pymysql

# 4. Copy AWS RDS Global CA bundle and DBRE health-check script
COPY certs/global-bundle.pem /etc/ssl/certs/rds-global-bundle.pem
COPY docker/dbre-toolbox/db_connect_check.py /opt/dbre/db_connect_check.py

# 5. Enforce non-root execution for container security
RUN useradd -m -u 1000 dbre && chown -R dbre:dbre /opt/dbre
USER dbre
WORKDIR /opt/dbre

CMD ["python3", "/opt/dbre/db_connect_check.py"]
```
* **`FROM`:** Sets the starting base image (`python:3.12.8-slim-bookworm`) and initializes a new build stage.
* **`ENV`:** Sets persistent environment variables inside the image (and every container started from it) for non-interactive installs, unbuffered Python logs, and default `verify-full` PostgreSQL TLS.
* **`RUN`:** Executes shell commands inside a new layer during `docker build` to install OS packages (`psql`, `mysql`, `ca-certificates`) and commits the filesystem changes.
* **`ARCH=$(uname -m)`** detects the container's CPU architecture at build time (`aarch64` on your Apple Silicon MacBook vs. `x86_64` on standard Intel/AMD cloud servers).
* We need it so the `Dockerfile` dynamically downloads the matching AWS CLI v2 binary (`awscli-exe-linux-aarch64.zip` or `awscli-exe-linux-x86_64.zip`), making the same `Dockerfile` portable across both Mac laptops and Linux cloud runners.
* **`"psycopg[binary]"`** installs `psycopg` bundled with pre-compiled C binaries (`libpq` and C speedups) via a ready-to-run wheel.
* This avoids installing heavy C compilers (`gcc`, `libpq-dev`) inside the slim Docker image, keeping builds fast and image size small.

### Step 2.3: Create `.dockerignore` at Repository Root (~/projects/ai-agentic-workflows)
```text
.git
.venv
.env
.env.*
!.env.example
**/__pycache__
**/.terraform
*.tfstate*
*.log
```

### Step 2.4: Build & Smoke-Test Locally
```bash
docker build -f docker/dbre-toolbox/Dockerfile -t sibashish/dbre-toolbox:v1.0.0 .

docker run --rm sibashish/dbre-toolbox:v1.0.0 bash -c \
  "whoami && psql --version && mysql --version && aws --version && python3 /opt/dbre/db_connect_check.py"
```
* **Image Name & Tag:** `sibashish/dbre-toolbox:v1.0.0` (set by the `-t` flag).
* **Storage Location:** Cached locally inside OrbStack's containerd image store (`/var/lib/docker` inside the OrbStack VM, backed on macOS at `~/Library/Group Containers/HUAQ24HBR6.dev.orbstack/`) until you push it to Docker Hub or AWS ECR via `docker push`.
* **`docker run --rm sibashish/dbre-toolbox:v1.0.0 ...`** spins up a temporary container from your `sibashish/dbre-toolbox:v1.0.0` image and automatically deletes (`--rm`) the container as soon as the command finishes.
* **`bash -c "whoami && ..."`** runs a chain of smoke tests inside the container—confirming it executes as the non-root `dbre` user, verifies `psql`, `mysql`, and `aws` CLI binaries are installed, and runs `db_connect_check.py`.

---

## 3. Bridge Networking With `docker-compose.yml`
### Why `docker compose`?

* **Background:** `docker build` only packages your `dbre-toolbox` image in isolation — it does not start it alongside your PostgreSQL (`pgvector`) database or connect their networks.
* **Image Building vs. Container Orchestration:** A `Dockerfile` + `docker build` **builds** a custom image, whereas `docker-compose.yml` + `docker compose up -d` **orchestrates and runs** one or more containers (configuring ports, volumes, `.env` secrets, and bridge networks). `docker compose` can either pull a prebuilt image (`image: ...`) or trigger a `Dockerfile` build (`build: ...`).
* **Why We Used `docker-compose.yml` for `pgvector`:** We **did not build** a custom `pgvector` image—we used `docker-compose.yml` to pull the official prebuilt `pgvector/pgvector:pg17` image from Docker Hub and declaratively start it with persistent storage (`pgvector_data`), port `5432`, `.env` credentials, and the `dbre_net` bridge network in one reproducible command. If we would have built pgvector from a Dockerfile instead of using the official pgvector/pgvector:pg17 image, we would have had to manually install C compilers (gcc, make, postgresql-server-dev-17), clone and compile the pgvector C extension from source, and lose automated upstream PostgreSQL + pgvector security patches—all while still needing docker run flags or docker-compose.yml to manage ports, volumes, and bridge networking.

* **Intent of This Step:** Use `docker compose` to orchestrate **both containers together** (`pgvector` + `dbre-toolbox`) on a shared private `bridge` network (`dbre_net`). This lets `dbre-toolbox` discover and query the database directly by its service hostname (`psql -h pgvector`) with a single command (`docker compose run --rm dbre-toolbox ...`).Docker pulls the pgvector/pgvector:pg17 image directly from Docker Hub (if not already cached locally) and launches a running PostgreSQL container from it
  
* **Using an explicit user-defined `bridge` network (`dbre_net`)** allows `dbre-toolbox` to reach the local `pgvector` container directly via internal DNS (`host="pgvector"`, `port=5432`) without exposing database traffic externally.
```bash
cd /Users/sibashish/projects/ai-agentic-workflows

cat << 'EOF' > docker-compose.yml
services:
  postgres-pgvector:
    image: pgvector/pgvector:pg17
    container_name: consensus_pgvector
    env_file:
      - .env
    ports:
      - "5432:5432"
    volumes:
      - pgvector_data:/var/lib/postgresql/data
    networks:
      - dbre_net
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U ${POSTGRES_USER:-dba_admin} -d ${POSTGRES_DB:-consensus_db}"]
      interval: 5s
      timeout: 5s
      retries: 5

  dbre-toolbox:
    build:
      context: .
      dockerfile: docker/dbre-toolbox/Dockerfile
    image: sibashish/dbre-toolbox:v1.0.0
    profiles: ["tools"]
    env_file:
      - .env
    environment:
      DB_HOST: postgres-pgvector
      PGPASSWORD: ${POSTGRES_PASSWORD}
    volumes:
      - ~/.aws:/home/dbre/.aws:ro
    networks:
      - dbre_net
    depends_on:
      postgres-pgvector:
        condition: service_healthy

networks:
  dbre_net:
    driver: bridge

volumes:
  pgvector_data:
EOF

```


### Test Bridge Connectivity Between Containers
```bash
# 1. Remove the old container instance (does NOT delete the pgvector_data volume)
docker rm -f consensus_pgvector

# 2. Start postgres-pgvector cleanly attached to the dbre_net bridge network
docker compose up -d postgres-pgvector

# 3. Verify bridge DNS connectivity from dbre-toolbox
docker compose run --rm -e PGSSLMODE=disable dbre-toolbox \
  psql -h postgres-pgvector -U dba_admin -d consensus_db -c "SELECT current_database(), inet_server_addr();"

```
* **`docker compose run --rm -e PGSSLMODE=disable dbre-toolbox`** launches a temporary `dbre-toolbox` container on the shared `dbre_net` bridge network, disables TLS for local Docker testing, and deletes (`--rm`) the container immediately after execution.
* **`psql -h postgres-pgvector -U dba_admin -d consensus_db -c "..."`** connects to your PostgreSQL container using its internal Compose DNS service name (`postgres-pgvector`) and prints the active database name and internal container IP address.
* **Username (`dba_admin`):** Passed explicitly via the `-U dba_admin` flag in your `psql` command (matching `POSTGRES_USER` in `.env`).
* **Password:** Loaded from `.env` via `env_file: .env`, though `psql` natively reads **`PGPASSWORD`** (not `POSTGRES_PASSWORD`)—so adding `PGPASSWORD: ${POSTGRES_PASSWORD}` under `environment:` in `docker-compose.yml` lets `psql` authenticate automatically without prompting.

---

## 4. Kubernetes Pod Deployment (`k8s/dbre-ops-pod.yaml`)
### Kubernetes Pod Deployment (`k8s/dbre-ops-pod.yaml`) — Quick Overview

* **Intent:** Package our `dbre-toolbox` image as a reusable, non-root operational utility pod (`dbre-ops-toolbox`) inside an isolated `database-ops` namespace so DBRE engineers can run live database diagnostics, migrations, and Secrets Manager TLS checks without storing static credentials in YAML manifests or Git.
* **Where Kubernetes Runs & How It Deploys the Pod:**
  * **Locally (Testing):** Runs on your MacBook via OrbStack's single-node Kubernetes cluster (`orb start k8s`). `envsubst < k8s/dbre-ops-pod.yaml | kubectl apply -f -` substitutes `${AWS_ACCOUNT_ID}`, `${AURORA_DB_HOST}`, and `${AURORA_SECRET_ARN}` in memory and instructs Kubernetes to create the `Namespace`, `ServiceAccount`, and `Pod` from `sibashish/dbre-toolbox:v1.0.0`.
  * **In Production (AWS EKS):** Runs on managed EKS worker nodes (EC2 or Fargate) inside your private VPC subnets using the exact same `kubectl apply` manifest.
* **How the Pod Connects to AWS Aurora:**
  * **Authentication (Zero Secrets):** In AWS EKS, the `://amazonaws.com` annotation on `dbre-ops-sa` triggers EKS's OIDC webhook to inject temporary IAM credentials (`DBREOpsPodRole`), letting `db_connect_check.py` fetch the database password from **AWS Secrets Manager** at runtime and connect over `verify-full` TLS (`TLSv1.3`).
  * **Network Path:** In AWS EKS, traffic stays completely inside your private VPC by adding an inbound rule on Aurora's Security Group (`port 5432`) allowing traffic from the EKS Node/Pod Security Group ID.
* **What We Need to Deploy the Same Pod in AWS EKS:**
  1. **Push Image to Registry:** Publish `sibashish/dbre-toolbox` to Docker Hub (via our GitHub Actions workflow) or Amazon ECR so EKS worker nodes can pull it.
  2. **Create IAM Role (`DBREOpsPodRole`) & OIDC Trust:** Configure an IAM role with `secretsmanager:GetSecretValue` permission trusted by your EKS cluster's OIDC provider (IRSA).
  3. **Allow VPC Security Group Traffic:** Add an ingress rule on Aurora's Security Group (`TCP 5432`) from your EKS worker node Security Group.
  4. **Point `kubectl` to EKS & Apply:** Run `aws eks update-kubeconfig --name <cluster-name> --region us-east-1`, export your 3 `envsubst` variables, and run `envsubst < k8s/dbre-ops-pod.yaml | kubectl apply -f -`.


In AWS EKS, attach an **IAM Role for Service Accounts (IRSA)** (`DBREOpsPodRole`) with `secretsmanager:GetSecretValue` permission so the pod authenticates to AWS Secrets Manager and Aurora with zero static credentials. We store `${...}` placeholders in Git and substitute live values dynamically at deploy time using `envsubst`.

### Step 4.1: Save `k8s/dbre-ops-pod.yaml` With `${...}` Placeholders (Safe for Git)
* **Kubernetes Manifest (`k8s/dbre-ops-pod.yaml`):** A declarative YAML configuration file containing three `---`-separated Kubernetes API resources (`Namespace`, `ServiceAccount`, and `Pod`). Instead of running fragile imperative `kubectl run` commands, it defines our desired operational pod state as version-controlled Infrastructure-as-Code—enforcing non-root execution (`runAsUser: 1000`), CPU/memory limits (`256Mi`–`512Mi`), IRSA IAM annotations, and standardized `AURORA_*` environment variables reproducibly across local OrbStack Kubernetes and AWS EKS.
* **`kubeconfig` Location (`~/.kube/config`):** Stored at `/Users/sibashish/.kube/config`. When `orb start k8s` runs, OrbStack automatically writes the local `orbstack` cluster API endpoint, TLS certificates, and active context (`current-context: orbstack`) into `~/.kube/config` (just as `aws eks update-kubeconfig --name <cluster>` does for Amazon EKS).


```yaml
apiVersion: v1
kind: Namespace
metadata:
  name: database-ops
---
apiVersion: v1
kind: ServiceAccount
metadata:
  name: dbre-ops-sa
  namespace: database-ops
  annotations:
    eks.amazonaws.com/role-arn: arn:aws:iam::${AWS_ACCOUNT_ID}:role/DBREOpsPodRole
---
apiVersion: v1
kind: Pod
metadata:
  name: dbre-ops-toolbox
  namespace: database-ops
  labels:
    app: dbre-ops-toolbox
spec:
  serviceAccountName: dbre-ops-sa
  securityContext:
    runAsNonRoot: true
    runAsUser: 1000
    fsGroup: 1000
  containers:
    - name: toolbox
      image: sibashish/dbre-toolbox:v1.0.0
      command: ["sleep", "infinity"]
      env:
        - name: AWS_REGION
          value: "us-east-1"
        - name: AURORA_DB_HOST
          value: "${AURORA_DB_HOST}"
        - name: AURORA_DB_NAME
          value: "consensus_db"
        - name: AURORA_DB_USER
          value: "dba_admin"
        - name: AURORA_SECRET_ARN
          value: "${AURORA_SECRET_ARN}"
      resources:
        requests:
          cpu: "100m"
          memory: "256Mi"
        limits:
          cpu: "500m"
          memory: "512Mi"
```

### Step 4.2: Derive Live Values From AWS STS & Terraform Into Environment Variables
We may need to run the following before setting the variables
```bash
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_CREDENTIAL_EXPIRATION && aws login && eval "$(aws configure export-credentials --format env)"
```
Perform the following steps
```bash
export AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export AURORA_DB_HOST=$(aws rds describe-db-clusters \
  --db-cluster-identifier fde-pgvector-dev \
  --query "DBClusters[0].Endpoint" \
  --output text)
export AURORA_SECRET_ARN=$(aws rds describe-db-clusters \
  --db-cluster-identifier fde-pgvector-dev \
  --query "DBClusters[0].MasterUserSecret.SecretArn" \
  --output text)

echo "Account: ${AWS_ACCOUNT_ID}"
echo "Host:    ${AURORA_DB_HOST}"
echo "Secret:  ${AURORA_SECRET_ARN}"

```

### Step 4.3: Render, Apply & Verify Locally (OrbStack K8s) vs. AWS EKS (IRSA)

```bash
# 1. Preview the fully rendered Kubernetes manifest without modifying the file in Git
envsubst < k8s/dbre-ops-pod.yaml

# 2. Start OrbStack's built-in single-node Kubernetes cluster on your MacBook and configure ~/.kube/config
orb start k8s
kubectl config current-context
kubectl get nodes

# 3. Apply the rendered manifest to your Kubernetes cluster
envsubst < k8s/dbre-ops-pod.yaml | kubectl apply -f -
kubectl get pods -n database-ops

# 4. Verify non-root user, CLI binaries, and injected AURORA_* env vars inside the pod
kubectl exec -n database-ops dbre-ops-toolbox -- bash -c "whoami && psql --version && aws --version && env | grep AURORA_"

# 5A. In Real AWS EKS (IRSA): EKS automatically injects OIDC web-identity tokens for DBREOpsPodRole:
# kubectl exec -n database-ops -it dbre-ops-toolbox -- python3 /opt/dbre/db_connect_check.py

# 5B. On Local MacBook (No EKS OIDC Webhook): Ensure Aurora is running, then pass active STS session credentials
aws rds start-db-cluster --db-cluster-identifier fde-pgvector-dev
aws rds wait db-cluster-available --db-cluster-identifier fde-pgvector-dev

docker run --rm \
  -e PGCONNECT_TIMEOUT=10 \
  -e AWS_ACCESS_KEY_ID \
  -e AWS_SECRET_ACCESS_KEY \
  -e AWS_SESSION_TOKEN \
  -e AWS_REGION=us-east-1 \
  -e AURORA_DB_HOST \
  -e AURORA_SECRET_ARN \
  sibashish/dbre-toolbox:v1.0.0

# 6. Clean up temporary local K8s resources and stop Aurora when finished
kubectl delete namespace database-ops
orb stop k8s
aws rds stop-db-cluster --db-cluster-identifier fde-pgvector-dev

```
* **It spun up a local single-node Kubernetes cluster on your MacBook via OrbStack, created an isolated database-ops namespace, and deployed a Pod (dbre-ops-toolbox) using the local Docker image you built (sibashish/dbre-toolbox:v1.0.0)—and it reached Aurora over the public internet using your MacBook's whitelisted IP address.

---

## 5. Automated CI/CD Pipeline (`.github/workflows/build-dbre-toolbox.yml`)

### Intent & Why This Step Helps
Manually running `docker build` and `docker push` from a developer laptop only produces a single-architecture image (`arm64` on Apple Silicon) and risks publishing untested or unpatched containers. This GitHub Actions pipeline automates the entire container supply chain:
* **Path-Filtered Triggers (`paths:`):** Rebuilds automatically on `main` only when `docker/dbre-toolbox/**`, `certs/global-bundle.pem`, or the workflow file itself changes—saving CI minutes on unrelated Python/docs edits.
* **Weekly Security Rebuild (`schedule: "0 6 * * 1"`):** Rebuilds from scratch (`no-cache: true`) every Monday at 06:00 UTC to pull upstream Debian Bookworm OS and AWS CLI security patches automatically.
* **Shift-Left Smoke Testing (`dbre-toolbox:ci-test`):** Validates non-root execution (`whoami == dbre`), CLI binaries (`psql`, `mysql`, `aws`), the RDS CA truststore (`/etc/ssl/certs/rds-global-bundle.pem`), and Python drivers **before** pushing anything to Docker Hub.
* **Multi-Architecture Publishing (`linux/amd64` + `linux/arm64`):** Uses QEMU + Docker Buildx to publish a single manifest supporting both Apple Silicon developer laptops (`arm64`) and cloud EKS/EC2 nodes (`amd64`), tagged with both `:latest` and immutable `:sha-<commit>` traceability.

---

### Step 5.1: Configure Docker Hub & GitHub Repository Secrets (One-Time Setup)

1. **Generate a Docker Hub Personal Access Token:**
   * Sign in to **`https://docker.com`** (or **`https://docker.com`**) → click your profile avatar → **Account Settings** → **Personal access tokens** → **Generate new token**.
   * Name it `github-actions-dbre-toolbox`, select **Read & Write** permissions, and copy the generated `dckr_pat_...` token immediately.

2. **Navigate Inside Your Repository to Add the Two Secrets:**
   * Open your repository page (**`https://github.com`**) — make sure you are inside the **repository** settings, not your personal profile settings.
   * Click the **Settings** tab in the top repository navigation bar (next to **Code**, **Issues**, **Pull requests**, **Actions**, **Projects**, **Security**, **Insights**).
   * In the left sidebar under the **Security** section, click **Secrets and variables** → **Actions**.
   * Click **New repository secret** and create **Secret 1**:
     * **Name *:** `DOCKERHUB_USERNAME`
     * **Secret *:** `sibashishpujari`
   * Click **New repository secret** again and create **Secret 2**:
     * **Name *:** `DOCKERHUB_TOKEN`
     * **Secret *:** *(paste your Docker Hub `dckr_pat_...` Personal Access Token)*

---

### Step 5.2: Create the Workflow File (`.github/workflows/build-dbre-toolbox.yml`)
### `.github/workflows/build-dbre-toolbox.yml` — Intent & Section Breakdown

* **Overall Intent:** Automates building, smoke-testing, and publishing a multi-architecture (`linux/amd64` + `linux/arm64`) `dbre-toolbox` Docker image to Docker Hub so every container release is tested, reproducible, and patched without manual laptop builds.

#### Key Sections & Purpose
* **`name:`** Sets the display name (**`Build, Test & Push DBRE Toolbox Image`**) shown in the GitHub Actions UI.
* **`on:` (Triggers):** Defines *when* the workflow runs:
  * **`push` + `paths`:** Triggers automatically on commits to `main` only when `docker/dbre-toolbox/**`, `certs/global-bundle.pem`, or the workflow file itself changes.
  * **`schedule` (`0 6 * * 1`):** Runs every Monday at 06:00 UTC to pull fresh Debian Bookworm OS and AWS CLI security patches.
  * **`workflow_dispatch`:** Enables a manual **Run workflow** button in the GitHub Actions UI.
* **`jobs.build-test-push` (`runs-on: ubuntu-latest`, `permissions: contents: read`):** Provisions a fresh Ubuntu GitHub-hosted runner with least-privilege read-only access to your repository code.
* **Multi-Arch Setup (`setup-qemu-action` & `setup-buildx-action`):** Enables QEMU CPU emulation and Docker Buildx so an `x86_64` GitHub runner can cross-compile both `linux/amd64` (cloud EKS/EC2) and `linux/arm64` (Apple Silicon Mac) images.
* **Shift-Left Smoke Test (`Build local test image` + `Verify non-root user...`):** Builds a single-arch test image (`dbre-toolbox:ci-test`) and runs `docker run --rm` to verify non-root user `dbre`, `psql`, `mysql`, `aws`, `/etc/ssl/certs/rds-global-bundle.pem`, and `db_connect_check.py` **before** publishing anything.
* **Docker Hub Auth & Multi-Arch Push (`login-action` + `build-push-action`):** Authenticates securely via `${{ secrets.DOCKERHUB_USERNAME }}` and `${{ secrets.DOCKERHUB_TOKEN }}` (using `no-cache` on Monday security rebuilds) and pushes `:latest` and immutable `:sha-<commit>` tags to Docker Hub.

```bash
cd /Users/sibashish/projects/ai-agentic-workflows
mkdir -p .github/workflows

cat << 'EOF' > .github/workflows/build-dbre-toolbox.yml
name: Build, Test & Push DBRE Toolbox Image

on:
  push:
    branches: ["main"]
    paths:
      - "docker/dbre-toolbox/**"
      - "certs/global-bundle.pem"
      - ".github/workflows/build-dbre-toolbox.yml"
  schedule:
    # Weekly rebuild every Monday at 06:00 UTC to pick up patched base OS packages
    - cron: "0 6 * * 1"
  workflow_dispatch:

jobs:
  build-test-push:
    runs-on: ubuntu-latest
    permissions:
      contents: read

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up QEMU for multi-architecture builds
        uses: docker/setup-qemu-action@v3

      - name: Set up Docker Buildx
        uses: docker/setup-buildx-action@v3

      - name: Build local test image & run smoke tests
        uses: docker/build-push-action@v6
        with:
          context: .
          file: docker/dbre-toolbox/Dockerfile
          load: true
          tags: dbre-toolbox:ci-test

      - name: Verify non-root user, CLI binaries, and Python drivers
        run: |
          docker run --rm dbre-toolbox:ci-test bash -c '
            set -e
            test "$(whoami)" = "dbre"
            psql --version
            mysql --version
            aws --version
            test -f /etc/ssl/certs/rds-global-bundle.pem
            python3 /opt/dbre/db_connect_check.py
          '

      - name: Log in to Docker Hub
        uses: docker/login-action@v3
        with:
          username: ${{ secrets.DOCKERHUB_USERNAME }}
          password: ${{ secrets.DOCKERHUB_TOKEN }}

      - name: Build & push multi-arch production image (amd64 + arm64)
        uses: docker/build-push-action@v6
        with:
          context: .
          file: docker/dbre-toolbox/Dockerfile
          platforms: linux/amd64,linux/arm64
          push: true
          pull: true
          no-cache: ${{ github.event_name == 'schedule' }}
          tags: |
            ${{ secrets.DOCKERHUB_USERNAME }}/dbre-toolbox:latest
            ${{ secrets.DOCKERHUB_USERNAME }}/dbre-toolbox:sha-${{ github.sha }}
EOF

cat .github/workflows/build-dbre-toolbox.yml
```

---

### Step 5.3: Commit, Push & Verify Live Pipeline Execution
1. **Commit and push the workflow to `main`:**
   ```bash
   git add .github/workflows/build-dbre-toolbox.yml
   git commit -m "Add multi-arch Docker build, smoke test, and Docker Hub CI/CD workflow"
   git push origin main
   ```
### How to Verify Green Checkmarks in GitHub Actions & Published Tags in Docker Hub

#### 1. Check the Build & Smoke Tests in GitHub Actions
1. Open your repository homepage: **`https://github.com`**.
2. Click the **Actions** tab in the top repository navigation bar (between **Pull requests** and **Projects**).
3. In the left sidebar under **All workflows**, click **Build, Test & Push DBRE Toolbox Image**.
4. Look at the workflow run list in the center pane:
   * A **green circle with a white checkmark** means the entire build, smoke test, and push succeeded.
   * Click the workflow run title (e.g., *"Add multi-arch Docker build..."*) → click the **`build-test-push`** job box to expand and inspect every step's logs (`Verify non-root user...`, `Log in to Docker Hub`, `Build & push multi-arch production image`).

---

#### 2. Check the Published Multi-Arch Image Tags in Docker Hub
1. Sign in to Docker Hub at **`https://docker.com`** (or open **`https://docker.com`**).
2. Click **Repositories** in the top navigation bar (or left menu) → click **`sibashishpujari/dbre-toolbox`** (direct link: **`https://docker.com/r/sibashishpujari/dbre-toolbox/tags`**).
3. Click the **Tags** tab and verify:
   * Both **`latest`** and **`sha-<commit-hash>`** tags appear with a recent **Last pushed** timestamp.
   * Under **OS / ARCH** for each tag, both **`linux/amd64`** and **`linux/arm64`** are listed.

You can check the docker from command line as well
```bash
docker buildx imagetools inspect sibashishpujari/dbre-toolbox:latest
```
## 6. What Happens Automatically Going Forward

* **Every Time You Edit Container Files on `main`:** Any push to `main` touching `docker/dbre-toolbox/**`, `certs/global-bundle.pem`, or `.github/workflows/build-dbre-toolbox.yml` triggers GitHub Actions to run your smoke tests and push a new `:latest` tag plus a new immutable `:sha-<commit>` tag (`linux/amd64` + `linux/arm64`) to Docker Hub (`sibashishpujari/dbre-toolbox`).
* **Every Monday at 06:00 UTC (`cron: "0 6 * * 1"`):** GitHub Actions runs a fresh `no-cache` build automatically to pull the latest Debian Bookworm OS and AWS CLI security patches—keeping `:latest` and `:sha-<commit>` up to date with zero manual effort.
