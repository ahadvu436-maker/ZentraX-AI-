# ZentraX AI — Google Cloud Run Deployment Guide

## 1. Deploy Backend (FastAPI)
```bash
cd backend
gcloud run deploy zentrax-backend \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --port 8000
```
After deployment finishes, copy the service URL (e.g., `https://zentrax-backend-xxxxx.a.run.app`).

## 2. Deploy Frontend (Next.js)
```bash
cd ../frontend
gcloud run deploy zentrax-frontend \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --port 3000 \
  --set-env-vars NEXT_PUBLIC_API_BASE_URL=https://YOUR_BACKEND_URL
```

## 3. Configure CORS on Backend
Update `ALLOWED_ORIGINS` on `zentrax-backend` with your frontend URL:
```bash
gcloud run services update zentrax-backend \
  --region us-central1 \
  --update-env-vars ALLOWED_ORIGINS=https://YOUR_FRONTEND_URL
```
