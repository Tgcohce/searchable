# Deployment Guide

This guide covers different deployment options for the Document Search & RAG System.

## Quick Start (Local Development)

### Prerequisites
- Python 3.8+ 
- Git
- Optional: Tesseract OCR for better text extraction

### Setup Steps

1. **Clone and setup the project:**
   ```bash
   git clone <repository-url>
   cd searchable
   python scripts/setup.py
   ```

2. **Configure environment:**
   ```bash
   cp .env.example .env
   # Edit .env file with your LLM API keys
   ```

3. **Start the backend:**
   ```bash
   python scripts/run_backend.py
   ```

4. **Start the frontend (in another terminal):**
   ```bash
   python scripts/run_frontend.py
   ```

5. **Access the application:**
   - Frontend: http://localhost:8501
   - Backend API: http://localhost:8000
   - API Documentation: http://localhost:8000/docs

## Docker Deployment

### Single Container
```bash
# Build the image
docker build -t document-search .

# Run backend only
docker run -p 8000:8000 -v $(pwd)/data:/app/data document-search

# Run frontend only
docker run -p 8501:8501 -e API_BASE_URL=http://host.docker.internal:8000 document-search python scripts/run_frontend.py
```

### Docker Compose (Recommended)
```bash
# Start both services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

## Production Deployment

### Environment Configuration

Create a production `.env` file:
```bash
# LLM Configuration
LLM_PROVIDER=openai
OPENAI_API_KEY=your_production_key

# Database (consider PostgreSQL for production)
DATABASE_URL=postgresql://user:pass@localhost/docdb

# Security
MAX_FILE_SIZE=104857600  # 100MB
LOG_LEVEL=WARNING

# Performance
CHUNK_SIZE=1024
MAX_SEARCH_RESULTS=50
```

### Reverse Proxy Setup (Nginx)

```nginx
server {
    listen 80;
    server_name your-domain.com;

    # Backend API
    location /api/ {
        proxy_pass http://localhost:8000/;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }

    # Frontend
    location / {
        proxy_pass http://localhost:8501/;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

### Systemd Service Files

**Backend Service** (`/etc/systemd/system/document-search-backend.service`):
```ini
[Unit]
Description=Document Search Backend
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/opt/document-search
Environment=PATH=/opt/document-search/venv/bin
ExecStart=/opt/document-search/venv/bin/python scripts/run_backend.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

**Frontend Service** (`/etc/systemd/system/document-search-frontend.service`):
```ini
[Unit]
Description=Document Search Frontend
After=network.target document-search-backend.service

[Service]
Type=simple
User=www-data
WorkingDirectory=/opt/document-search
Environment=PATH=/opt/document-search/venv/bin
ExecStart=/opt/document-search/venv/bin/python scripts/run_frontend.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Enable and start services:
```bash
sudo systemctl enable document-search-backend
sudo systemctl enable document-search-frontend
sudo systemctl start document-search-backend
sudo systemctl start document-search-frontend
```

## Cloud Deployment Options

### AWS EC2
1. Launch EC2 instance (t3.medium or larger recommended)
2. Install Docker and Docker Compose
3. Clone repository and run with docker-compose
4. Configure security groups for ports 80/443
5. Use Application Load Balancer for high availability

### Google Cloud Run
```bash
# Build and push to Google Container Registry
gcloud builds submit --tag gcr.io/PROJECT_ID/document-search

# Deploy to Cloud Run
gcloud run deploy document-search \
  --image gcr.io/PROJECT_ID/document-search \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2
```

### Azure Container Instances
```bash
# Create resource group
az group create --name document-search-rg --location eastus

# Deploy container
az container create \
  --resource-group document-search-rg \
  --name document-search \
  --image your-registry/document-search:latest \
  --ports 8000 8501 \
  --memory 4 \
  --cpu 2
```

## Database Scaling

### PostgreSQL Setup
```sql
-- Create database
CREATE DATABASE docdb;
CREATE USER docuser WITH PASSWORD 'secure_password';
GRANT ALL PRIVILEGES ON DATABASE docdb TO docuser;

-- Install pgvector extension
CREATE EXTENSION vector;
```

Update `.env`:
```bash
DATABASE_URL=postgresql://docuser:secure_password@localhost/docdb
```

### Database Migration
```python
# Run this script to migrate from SQLite to PostgreSQL
python scripts/migrate_database.py --from sqlite:///./data/documents.db --to postgresql://user:pass@localhost/docdb
```

## Monitoring and Logging

### Health Checks
- Backend: `GET /status`
- Frontend: Check if Streamlit is responding

### Log Aggregation
Configure log forwarding to your preferred service:
- ELK Stack (Elasticsearch, Logstash, Kibana)
- Splunk
- CloudWatch (AWS)
- Stackdriver (GCP)

### Metrics
Monitor these key metrics:
- Document upload success rate
- Search response time
- Chat response time
- Memory usage
- Disk usage (for document storage)

## Security Considerations

### API Security
- Use HTTPS in production
- Implement rate limiting
- Add authentication/authorization
- Validate file uploads
- Sanitize user inputs

### File Security
- Scan uploaded files for malware
- Limit file types and sizes
- Store files in secure location
- Regular backup of documents and database

### Environment Security
- Use secrets management (AWS Secrets Manager, etc.)
- Regular security updates
- Network isolation
- Access logging

## Backup and Recovery

### Automated Backups
```bash
#!/bin/bash
# backup.sh
DATE=$(date +%Y%m%d_%H%M%S)

# Backup database
pg_dump docdb > backups/db_backup_$DATE.sql

# Backup documents
tar -czf backups/docs_backup_$DATE.tar.gz data/uploads/

# Backup vector index
tar -czf backups/index_backup_$DATE.tar.gz data/faiss_index*

# Clean old backups (keep 30 days)
find backups/ -name "*.sql" -mtime +30 -delete
find backups/ -name "*.tar.gz" -mtime +30 -delete
```

### Recovery Process
1. Restore database from backup
2. Restore document files
3. Restore vector index
4. Restart services
5. Verify functionality

## Troubleshooting

### Common Issues

**Backend won't start:**
- Check database connection
- Verify all dependencies installed
- Check port availability
- Review error logs

**Frontend can't connect to backend:**
- Verify backend is running
- Check API_BASE_URL configuration
- Test backend endpoint directly

**Search not working:**
- Check if documents are uploaded
- Verify embedding model loaded
- Check FAISS index exists
- Review search logs

**OCR not working:**
- Install Tesseract OCR
- Check language packs installed
- Verify file permissions

### Performance Optimization

**For large document collections:**
- Use PostgreSQL with pgvector
- Implement document chunking strategies
- Add caching layer (Redis)
- Scale horizontally with load balancer

**For high query volume:**
- Implement query caching
- Use async processing for uploads
- Add rate limiting
- Monitor and optimize database queries

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review application logs
3. Check GitHub issues
4. Contact support team
