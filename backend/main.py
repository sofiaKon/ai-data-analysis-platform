import logging
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, status
from psycopg.errors import UniqueViolation
from pydantic import BaseModel, Field

from backend.agent_worker import AgentWorker
from backend.schemas import CommentRequest
from backend.storage import (
    get_comment, get_comments, init_db, queue_comment, queue_pending, save_comment,
)
from backend.youtube_service import extract_video_id, fetch_comments

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
worker = AgentWorker()
id_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    worker.start()
    logger.info('Database connected; Gemini worker started')
    try:
        yield
    finally:
        worker.stop()


app = FastAPI(title='AI Agent & Machine Learning API', lifespan=lifespan, openapi_tags=[{'name': name} for name in ['System', 'AI Agent', 'YouTube Integration', 'Titanic']])


class YouTubeImportRequest(BaseModel):
    video: str = Field(min_length=1)
    limit: int = Field(default=20, ge=1, le=100)


class AskRequest(BaseModel):
    content: str = Field(min_length=1)


class QueueRequest(BaseModel):
    limit: int = Field(default=20, ge=1, le=100)


@app.get('/', tags=['System'])
def home():
    return {'status': 'success', 'message': 'FastAPI backend is running'}


@app.get('/health', tags=['System'])
def health():
    return {'status': 'ok', 'worker_running': bool(worker.thread and worker.thread.is_alive())}


@app.post('/webhook/comment', status_code=status.HTTP_202_ACCEPTED, tags=['AI Agent'])
def receive_comment(comment: CommentRequest):
    try:
        save_comment(comment)
    except UniqueViolation as exc:
        raise HTTPException(
            status_code=409, detail='Comment ID already exists') from exc
    queue_comment(comment.comment_id)
    return {'message': 'Comment queued', 'comment_id': comment.comment_id, 'status': 'queued'}


@app.post('/ask', status_code=status.HTTP_202_ACCEPTED, tags=['AI Agent'])
def ask_gemini(request: AskRequest):
    content = request.content.strip()
    if not content:
        raise HTTPException(status_code=422, detail='Comment cannot be empty')
    comment = CommentRequest(
        comment_id=f'cmt-{uuid.uuid4().hex}', post_id='streamlit-app',
        author='user', platform='streamlit', content=content,
    )
    save_comment(comment)
    queue_comment(comment.comment_id)
    return {'message': 'Request queued', 'comment_id': comment.comment_id, 'status': 'queued'}


@app.get('/comments', tags=['AI Agent'])
def list_comments():
    return get_comments()


@app.get('/comments/{comment_id}', tags=['AI Agent'])
def comment_details(comment_id: str):
    comment = get_comment(comment_id)
    if comment is None:
        raise HTTPException(status_code=404, detail='Comment not found')
    return comment


@app.post('/comments/queue-pending', status_code=status.HTTP_202_ACCEPTED, tags=['AI Agent'])
def queue_pending_comments(request: QueueRequest):
    ids = queue_pending(request.limit)
    return {'queued': len(ids), 'comment_ids': ids}


@app.post('/comments/{comment_id}/generate-reply', status_code=status.HTTP_202_ACCEPTED, tags=['AI Agent'])
def generate_comment_reply(comment_id: str):
    comment = get_comment(comment_id)
    if comment is None:
        raise HTTPException(status_code=404, detail='Comment not found')
    if not queue_comment(comment_id):
        return {'comment_id': comment_id, 'status': comment['status'], 'message': 'Already queued or processing'}
    return {'comment_id': comment_id, 'status': 'queued', 'message': 'Reply queued'}


@app.post('/youtube/import', tags=['YouTube Integration'])
def import_youtube_comments(request: YouTubeImportRequest):
    try:
        video_id = extract_video_id(request.video)
        fetched = fetch_comments(video_id, request.limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (RuntimeError, requests.RequestException) as exc:
        logger.exception('YouTube import failed')
        raise HTTPException(
            status_code=502, detail='YouTube import failed. Check FastAPI logs.') from exc
    imported = 0
    for item in fetched:
        try:
            save_comment(CommentRequest(**item))
            imported += 1
        except UniqueViolation:
            continue
    logger.info('YouTube import: video=%s fetched=%s imported=%s duplicates=%s',
                video_id, len(fetched), imported, len(fetched) - imported)
    return {'video_id': video_id, 'fetched': len(fetched),
            'imported': imported, 'duplicates': len(fetched) - imported}


@app.get('/ml/titanic/models', tags=['Titanic'])
def titanic_models():
    path = ROOT / 'reports' / 'titanic' / 'model_comparison.csv'
    if not path.exists():
        raise HTTPException(
            status_code=404, detail='Titanic model comparison file not found')
    return pd.read_csv(path).to_dict(orient='records')


@app.get('/ml/titanic/predictions', tags=['Titanic'])
def titanic_predictions():
    path = ROOT / 'reports' / 'titanic' / 'titanic_predictions.csv'
    if not path.exists():
        raise HTTPException(
            status_code=404, detail='Titanic predictions file not found')
    return pd.read_csv(path).to_dict(orient='records')
