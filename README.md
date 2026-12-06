# ACA Transcription Parallel

A Python application for transcribing call audio files and storing results in MongoDB.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set up MongoDB:
   - Install MongoDB locally or use a cloud service like MongoDB Atlas
   - Set the `MONGODB_URL` environment variable in your `.env` file:
     ```
     MONGODB_URL=mongodb://localhost:27017/Auto_Call_Auditor
     ```
     Or for MongoDB Atlas:
     ```
     MONGODB_URL=mongodb+srv://username:password@cluster.mongodb.net/Auto_Call_Auditor
     ```

3. Configure other environment variables in `.env`:
   ```
   GOOGLE_API_KEY=your_google_api_key
   GROQ_API_KEY=your_groq_api_key
   ```

## Database Migration from MSSQL to MongoDB

This project has been converted from MSSQL to MongoDB. The main changes:

- **Call_Details collection**: Stores call metadata
- **TranscriptRecord collection**: Stores transcription results and scores
- **DoctorSchedule collection**: Stores doctor information for validation

## Usage

### Automatic Processing
```bash
python call_transcriptor_parallel.py
```

### Manual Processing API
```bash
uvicorn manual_transcriptor:app --host 0.0.0.0 --port 8000
```

### Scheduled Processing
```bash
python scheduler.py
```

## API Endpoints

- `POST /transcript`: Process specific call IDs
- `GET /health`: Health check