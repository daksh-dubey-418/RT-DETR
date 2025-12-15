# MLOps Architecture & Implementation Plan
# RT-DETR Polyp Detection - Production Training Pipeline

## Table of Contents
1. [Architecture Overview](#architecture-overview)
2. [Infrastructure Components](#infrastructure-components)
3. [Authentication & Security](#authentication--security)
4. [Integration with Existing Systems](#integration-with-existing-systems)
5. [Dataset Version Workflow](#dataset-version-workflow)
6. [Notification System](#notification-system)
7. [Implementation Roadmap](#implementation-roadmap)
8. [Infrastructure Specifications](#infrastructure-specifications)

---

## Architecture Overview

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         VPC (Existing)                                      │
│                                                                             │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                    ECS Cluster (Always-On)                             │ │
│  │                                                                        │ │
│  │  Existing Services:                                                    │ │
│  │  - Site Management Portal (Super Admin Auth)                           │ │
│  │  - Dataset Management Portal (Clinician Review + Version Creation)     │ │
│  │  - Backend API (Model Registration & Assignment)                       │ │
│  │                                                                        │ │
│  │  New Services:                                                         │ │
│  │  ┌──────────────────────────────────────────────────────────────────┐  │ │
│  │  │  MLflow Tracking Server (Port 5000)                              │  │ │
│  │  │  - RDS PostgreSQL Backend                                        │  │ │
│  │  │  - S3 Artifacts Storage                                          │  │ │
│  │  │  - Cloud Map Service Discovery: mlflow.local                     │  │ │
│  │  │  - Built-in UI for monitoring, metrics, and gate visualization   │  │ │
│  │  └──────────────────────────────────────────────────────────────────┘  │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │         EC2 Training Instance (On-Demand, Private Subnet)              │ │
│  │         - Connects to MLflow via Cloud Map (mlflow.local)              │ │
│  │         - No public internet required                                  │ │
│  │         - Security Group: Training-SG                                  │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
                              ▲                    ▲
                              │                    │
                    ┌─────────┴────────┐  ┌────────┴─────────┐
                    │  Human Access    │  │  Machine Access  │
                    │  (Browser)       │  │  (EC2 Training)  │
                    └──────────────────┘  └──────────────────┘
                              │                    │
                    ┌─────────▼────────┐           │
                    │  Public ALB      │           │
                    │  + Lambda Auth   │           │
                    │  (Port 443)      │           │
                    └──────────────────┘           │
                              │                    │
                              ▼                    ▼
                    /mlflow/* → ECS MLflow    Cloud Map
                                              mlflow.local:5000
```

### Dual-Path Access Model

#### Path 1: Human Access (Browser)
```
Internet → Public ALB (HTTPS) → Lambda Authorizer → ECS MLflow UI
```

**Use Cases**:
- Super Admin views training experiments via MLflow UI
- Review model performance metrics and gate results
- Compare model versions side-by-side
- Monitor real-time training progress (auto-refresh)
- View system metrics (CPU, GPU, memory)
- Access artifacts (ONNX models, configs, plots)

**Security**:
- Lambda validates session with Site Management API
- Cookie-based authentication
- HTTPS only
- Audit logging

#### Path 2: Machine Access (EC2 Training)
```
EC2 Training Instance → Cloud Map (mlflow.local:5000) → ECS MLflow API
```

**Use Cases**:
- Training script logs metrics
- System metrics logging
- Model registration
- Artifact upload

**Security**:
- VPC internal only (no public access)
- Security Group restrictions
- Source IP validation
- IAM role-based S3/RDS access

---

## Infrastructure Components

### 1. MLflow Tracking Server (ECS Fargate)

**Configuration**:
```yaml
Service: mlflow-tracking
Launch Type: Fargate
CPU: 512 (0.5 vCPU)
Memory: 1024 MB
Port: 5000
Network Mode: awsvpc

Service Discovery:
  Namespace: local
  Service Name: mlflow
  DNS: mlflow.local
  Port: 5000

Environment Variables:
  MLFLOW_BACKEND_STORE_URI: postgresql://...
  MLFLOW_DEFAULT_ARTIFACT_ROOT: s3://mlflow-artifacts/
  MLFLOW_TRACKING_TOKEN: ${SECRET_TOKEN}

Security Groups:
  Inbound:
    - Port 5000 from ALB-SG (for human access)
    - Port 5000 from Training-SG (for EC2 access)
  Outbound:
    - Port 5432 to RDS-SG
    - Port 443 to S3 (via VPC endpoint)
```

**Dockerfile**:
```dockerfile
FROM python:3.9-slim

# Install MLflow and dependencies
RUN pip install mlflow==2.9.0 psycopg2-binary boto3

# Expose port
EXPOSE 5000

# Start MLflow server
CMD mlflow server \
    --host 0.0.0.0 \
    --port 5000 \
    --backend-store-uri ${MLFLOW_BACKEND_STORE_URI} \
    --default-artifact-root ${MLFLOW_DEFAULT_ARTIFACT_ROOT}
```

### 2. MLflow Built-in UI Capabilities

**Purpose**: Comprehensive monitoring and visualization without custom dashboard

**What's Included Out-of-the-Box**:
- Real-time metrics visualization (auto-refreshes during training)
- Training progress tracking (loss, mAP, sensitivity, specificity)
- Safety gate status monitoring (all gates logged as metrics/params)
- System metrics dashboard (CPU, GPU, memory from system_metrics_logger)
- Model comparison (compare multiple runs side-by-side)
- Experiment history and search
- Artifact browser (ONNX models, configs, plots, logs)
- Model registry for version management

**Gate Visualization**:
All safety gates are logged to MLflow and visible in the UI:
- `gate/DataSanityGate/status`: PASSED/FAILED
- `gate/LossExplosionGate/status`: PASSED/FAILED  
- `gate/PerformanceRegressionGate/status`: PASSED/FAILED
- Gate failure reasons logged as parameters

**Benefits**:
- No custom dashboard development required
- Zero additional infrastructure cost
- Production-ready and battle-tested
- Fully functional for all monitoring needs
- Future custom dashboard optional (only if specific branding/integration needed)

### 3. Cloud Map Service Discovery

**Purpose**: Provides private DNS resolution within VPC

**Configuration**:
```yaml
Namespace: local (private DNS namespace)
Service: mlflow
DNS Name: mlflow.local
Type: A record
TTL: 60 seconds
Health Check: TCP port 5000
```

**Benefits**:
- No public DNS required
- Automatic service discovery
- Health-aware routing
- Zero configuration for clients

### 4. Application Load Balancer (Public)

**Purpose**: Human access to MLflow UI with authentication

**Configuration**:
```yaml
Scheme: internet-facing
Subnets: Public subnets
Security Group: ALB-SG

Listener Rules:
  - Path: /mlflow/*
    Priority: 10
    Authenticate:
      Type: Lambda
      LambdaArn: arn:aws:lambda:...:function:mlflow-auth
    Forward:
      TargetGroup: mlflow-ecs-tg
```

### 5. EC2 Training Instance

**Configuration**:
```yaml
Instance Type: g4dn.xlarge
AMI: Deep Learning AMI (Ubuntu)
Subnet: Private subnet
Security Group: Training-SG

IAM Role Permissions:
  - S3: Read/Write to mlflow-artifacts bucket
  - S3: Read from dataset bucket
  - Secrets Manager: Read MLflow credentials
  - CloudWatch: Write logs and metrics
  - EC2: Terminate self (for auto-shutdown)

User Data:
  - Install training dependencies
  - Set MLFLOW_TRACKING_URI=http://mlflow.local:5000
  - Download dataset from Dataset Management API
  - Run training with safety gates
  - Upload results to on-premise API
  - Self-terminate on completion
```

---

## Authentication & Security

### Human Access Authentication

**Lambda Authorizer Function**:
```python
import requests
import json

def lambda_handler(event, context):
    """
    Validates Super Admin session with Site Management API
    """
    # Extract session cookie
    cookies = event.get('headers', {}).get('cookie', '')
    
    # Validate with existing Site Management API
    try:
        response = requests.post(
            'http://site-management.local/api/auth/validate',
            headers={'Cookie': cookies},
            timeout=5
        )
        
        if response.status_code == 200:
            user = response.json()
            
            # Only allow Super Admin role
            if user.get('role') != 'super_admin':
                return generate_deny_policy(event['methodArn'])
            
            # Log access for audit
            log_access(user['user_id'], event['path'])
            
            return generate_allow_policy(
                event['methodArn'],
                user['user_id'],
                user
            )
        else:
            return generate_deny_policy(event['methodArn'])
            
    except Exception as e:
        print(f"Auth error: {e}")
        return generate_deny_policy(event['methodArn'])

def generate_allow_policy(resource, principal_id, context):
    return {
        'principalId': principal_id,
        'policyDocument': {
            'Version': '2012-10-17',
            'Statement': [{
                'Action': 'execute-api:Invoke',
                'Effect': 'Allow',
                'Resource': resource
            }]
        },
        'context': context
    }

def generate_deny_policy(resource):
    return {
        'principalId': 'unauthorized',
        'policyDocument': {
            'Version': '2012-10-17',
            'Statement': [{
                'Action': 'execute-api:Invoke',
                'Effect': 'Deny',
                'Resource': resource
            }]
        }
    }
```

### Machine Access Security

**Security Group Rules**:
```yaml
Training-SG (EC2):
  Inbound: None (no inbound access)
  Outbound:
    - Port 5000 to MLflow-SG (MLflow API)
    - Port 443 to S3 VPC Endpoint
    - Port 443 to Dataset Management API
    - Port 443 to On-Premise API

MLflow-SG (ECS):
  Inbound:
    - Port 5000 from ALB-SG (human access)
    - Port 5000 from Training-SG (machine access)
  Outbound:
    - Port 5432 to RDS-SG
    - Port 443 to S3 VPC Endpoint
```

### Network Isolation

```
Public Subnet:
  - ALB only
  - No direct access to services

Private Subnet (ECS):
  - MLflow Tracking Server
  - Training Monitor Dashboard
  - Site Management Portal
  - Dataset Management Portal
  - Backend API

Private Subnet (Data):
  - RDS PostgreSQL
  - No internet access

Private Subnet (Compute):
  - EC2 Training Instance
  - Outbound only via NAT Gateway
```

### VPC Endpoints

**Purpose**: Private access to AWS services without internet

**Required Endpoints**:
- S3 (Gateway Endpoint - Free)
- Secrets Manager (Interface Endpoint)
- CloudWatch Logs (Interface Endpoint)

**Benefits**:
- No data traverses public internet
- Lower latency
- Better security
- Reduced NAT Gateway costs

---

**Last Updated**: 2025-11-26
**Version**: 2.0
**Status**: Production Ready

## Integration with Existing Systems

### 1. Site Management Portal Integration

**Purpose**: Unified authentication and user management

**Integration Points**:
- Lambda Authorizer validates sessions via Site Management API
- Super Admin users can access MLflow UI
- Audit logs sent to Site Management for compliance

**API Endpoint Required**:
```
POST /api/auth/validate
Headers:
  Cookie: session_token=...
  
Response:
{
  "user_id": "admin123",
  "role": "super_admin",
  "email": "admin@example.com",
  "permissions": ["view_mlflow", "manage_models"]
}
```

### 2. Dataset Management Portal Integration

**Purpose**: Trigger training when new dataset version is created

**Workflow**:
```
1. Clinician reviews and annotates data
2. Clinician marks review as complete
3. Backend creates new dataset version
4. Backend triggers Azure DevOps pipeline
5. Pipeline provisions EC2 instance
6. EC2 downloads dataset via Dataset Management API
7. Training runs with safety gates
8. Results uploaded to MLflow
9. Model registered via Backend API
```

**API Endpoints Required**:
```
GET /api/dataset-versions/{version_id}/download
Headers:
  Authorization: Bearer {training_token}
  
Response:
{
  "version_id": "v1.2.3",
  "download_url": "s3://datasets/v1.2.3/",
  "annotations_url": "s3://datasets/v1.2.3/annotations.json",
  "metadata": {
    "train_samples": 1250,
    "val_samples": 312,
    "classes": ["polyp"],
    "created_by": "clinician@example.com",
    "created_at": "2025-11-24T10:00:00Z"
  }
}
```

### 3. Backend API Integration (On-Premise)

**Purpose**: Model registration and assignment for deployment

**Workflow**:
```
1. Training completes successfully
2. Performance Regression Gate passes
3. Model exported to ONNX
4. Model registered in MLflow
5. Training script calls Backend API to register model
6. Super Admin assigns model to sites via Backend UI
7. Sites download model for inference
```

**API Endpoints Required**:
```
POST /api/models/register
Headers:
  Authorization: Bearer {training_token}
  
Body:
{
  "model_name": "polyp-detector-resnet18",
  "version": "1.2.3",
  "mlflow_run_id": "abc123...",
  "mlflow_model_uri": "models:/polyp-detector/1",
  "onnx_s3_path": "s3://models/polyp-detector-v1.2.3.onnx",
  "metrics": {
    "map": 0.823,
    "sensitivity": 0.891,
    "specificity": 0.945
  },
  "dataset_version": "v1.2.3",
  "trained_at": "2025-11-24T15:30:00Z"
}

Response:
{
  "model_id": "model_789",
  "status": "registered",
  "available_for_assignment": true
}
```

---

## Dataset Version Workflow

### Complete End-to-End Flow

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. Data Annotation & Review (Dataset Management Portal)         │
│    - Clinician annotates polyp images                           │
│    - Marks annotations as reviewed                              │
│    - System validates annotation quality                        │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│ 2. Dataset Version Creation (Backend API)                       │
│    - POST /api/dataset-versions/create                          │
│    - Generates version ID (e.g., v1.2.3)                        │
│    - Uploads to S3 with COCO format                             │
│    - Triggers Azure DevOps pipeline                             │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│ 3. Azure DevOps Pipeline Triggered                              │
│    - Webhook from Dataset Management API                        │
│    - Pipeline parameters: dataset_version=v1.2.3                │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│ 4. EC2 Training Instance Provisioned                            │
│    - Launch g4dn.xlarge in private subnet                       │
│    - User Data script installs dependencies                     │
│    - Sets MLFLOW_TRACKING_URI=http://mlflow.local:5000          │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│ 5. Dataset Download (data_pipelines)                            │
│    - python -m scripts.data_pipelines.cli_detection \                   │
│      --api-url http://dataset-api.local/api/v1/... \            │
│      --dataset-version-ids v1.2.3 \                             │
│      --step full                                                │
│    - Downloads images and annotations from S3                   │
│    - Converts to COCO format                                    │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│ 6. Training with Safety Gates                                   │
│    - Data Sanity Gate validates dataset                         │
│    - Training runs with Loss Explosion Gate monitoring          │
│    - Metrics logged to MLflow (mlflow.local:5000)               │
│    - Performance Regression Gate validates results              │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│ 7. Model Registration                                           │
│    - Export to ONNX                                             │
│    - Register in MLflow Model Registry                          │
│    - Upload ONNX to S3                                          │
│    - Call Backend API to register model                         │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│ 8. Notification & Cleanup                                       │
│    - Send email/Slack notification to Super Admin               │
│    - Include MLflow tracking URL                                │
│    - EC2 instance self-terminates                               │
└─────────────────────────────────────────────────────────────────┘
```

---

## Notification System

### Training Start Notification

**Trigger**: Azure DevOps pipeline starts training

**Implementation**:
```python
def notify_training_start(dataset_version, mlflow_run_id):
    """Send notification when training starts"""
    
    # MLflow tracking URL (public ALB)
    tracking_url = f"https://your-domain.com/mlflow/#/experiments/1/runs/{mlflow_run_id}"
    
    # Email notification
    send_email(
        to="admin@example.com",
        subject=f"Training Started: Dataset v{dataset_version}",
        body=f"""
        Training has started for dataset version {dataset_version}.
        
        Track progress here:
        {tracking_url}
        
        Estimated completion: 4-6 hours
        
        You will receive another notification when training completes.
        """
    )
    
    # Slack notification (optional)
    send_slack_message(
        channel="#ml-training",
        message=f"🚀 Training started for dataset v{dataset_version}\n"
                f"Track: {tracking_url}"
    )
```

### Training Completion Notification

**Trigger**: Training completes (success or failure)

**Implementation**:
```python
def notify_training_complete(dataset_version, mlflow_run_id, status, metrics):
    """Send notification when training completes"""
    
    tracking_url = f"https://your-domain.com/mlflow/#/experiments/1/runs/{mlflow_run_id}"
    
    if status == "success":
        subject = f"✓ Training Completed: Dataset v{dataset_version}"
        body = f"""
        Training completed successfully!
        
        Dataset Version: {dataset_version}
        
        Performance Metrics:
        - mAP: {metrics['map']:.3f}
        - Sensitivity: {metrics['sensitivity']:.3f}
        - Specificity: {metrics['specificity']:.3f}
        
        Model has been registered and is ready for assignment.
        
        View details: {tracking_url}
        Assign model: https://your-domain.com/admin/models
        """
    else:
        subject = f"✗ Training Failed: Dataset v{dataset_version}"
        body = f"""
        Training failed. Please review the logs.
        
        Failure reason: {metrics.get('failure_reason', 'Unknown')}
        
        View logs: {tracking_url}
        """
    
    send_email(to="admin@example.com", subject=subject, body=body)
    send_slack_message(channel="#ml-training", message=body)
```

### Gate Failure Notifications

**Trigger**: Any safety gate fails

**Implementation**:
```python
def notify_gate_failure(gate_name, failure_reason, mlflow_run_id):
    """Send immediate notification on gate failure"""
    
    tracking_url = f"https://your-domain.com/mlflow/#/experiments/1/runs/{mlflow_run_id}"
    
    send_email(
        to="admin@example.com",
        subject=f"⚠️ {gate_name} Failed",
        body=f"""
        ALERT: {gate_name} has failed during training.
        
        Failure Reason: {failure_reason}
        
        Training has been stopped to prevent wasted resources.
        
        View diagnostics: {tracking_url}
        
        Action Required:
        - Review the failure diagnostics
        - Fix the underlying issue
        - Restart training if needed
        """,
        priority="high"
    )
```

---

## Implementation Roadmap

### Phase 1: MLflow with Dual-Path Access (Week 1-2)

**Tasks**:
1. Create MLflow ECS service with Cloud Map
2. Configure Security Groups for dual-path access
3. Set up RDS PostgreSQL backend
4. Set up S3 artifacts bucket
5. Configure ALB with Lambda Authorizer (human access)
6. Test both access paths

**Deliverables**:
- MLflow accessible at https://your-domain.com/mlflow (humans)
- MLflow accessible at http://mlflow.local:5000 (machines)
- Authentication working for human access
- No authentication required for machine access
- Built-in UI provides all monitoring capabilities (no custom dashboard needed)

**Cost Savings**:
- No custom dashboard development (~2-3 weeks saved)
- No additional ECS service (~$7/month saved)
- Total infrastructure cost: ~$86/month (instead of ~$93/month)

### Phase 2: Integration with Existing Systems (Week 3)

**Tasks**:
1. Create Lambda Authorizer integrated with Site Management API
2. Add validation endpoint to Site Management API
3. Test Super Admin access to MLflow UI
4. Create Dataset Management API endpoint for dataset download
5. Test dataset download from EC2 instance
6. Create Backend API endpoint for model registration
7. Test model registration flow

**Deliverables**:
- Super Admin can access MLflow UI
- Training instance can download datasets
- Training instance can register models

### Phase 3: Notification System (Week 4)

**Tasks**:
1. Set up email service (SES or existing email system)
2. Set up Slack webhook (optional)
3. Implement training start notifications
4. Implement training completion notifications
5. Implement gate failure notifications
6. Test all notification scenarios

**Deliverables**:
- Email notifications working
- Slack notifications working (optional)
- Super Admin receives tracking URLs

### Phase 4: Azure DevOps Pipeline (Week 5-6)

**Tasks**:
1. Create pipeline triggered by Dataset Management API
2. Add EC2 provisioning step
3. Add dataset download step (scripts.data_pipelines)
4. Add training execution step (with safety gates)
5. Add model registration step
6. Add notification steps
7. Add cleanup and EC2 termination step
8. Test end-to-end pipeline

**Deliverables**:
- Automated pipeline from dataset version → trained model
- All safety gates integrated
- Notifications sent at each stage

### Phase 5: Production Hardening (Week 7-8)

**Tasks**:
1. Set up CloudWatch dashboards
2. Configure all alerts
3. Implement cost monitoring
4. Security audit
5. Load testing
6. Documentation
7. Team training
8. Production deployment

**Deliverables**:
- Production-ready system
- Monitoring and alerting configured
- Documentation complete
- Team trained

---

## Infrastructure Specifications

### Component Specifications

| Component | Specification |
|-----------|--------------|
| **ECS Services** | |
| MLflow Tracking | 0.5 vCPU, 1GB RAM, Fargate (includes built-in UI) |
| **Database** | |
| RDS PostgreSQL | db.t3.small, 2 vCPU, 2GB RAM, 20GB SSD |
| **Storage** | |
| S3 Artifacts | 100GB with lifecycle policies |
| CloudWatch Logs | 5GB/month retention |
| **Networking** | |
| Cloud Map | Service Discovery (mlflow.local) |
| VPC Endpoints | S3 (Gateway), Secrets Manager, CloudWatch |
| **Training** | |
| EC2 Instance | g4dn.xlarge, 4 vCPU, 16GB RAM, 1x T4 GPU |
| **Notifications** | |
| Email Service | SES (1000 emails/month) |
| Slack Integration | Webhook-based (optional) |
