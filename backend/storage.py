import os
from datetime import datetime, timezone

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

load_dotenv()


def get_connection():
    database_url = os.getenv('DATABASE_URL')
    if not database_url:
        raise RuntimeError('DATABASE_URL is not configured in .env')
    return psycopg.connect(database_url, row_factory=dict_row, connect_timeout=15)


def init_db():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT 1 FROM public.comments LIMIT 1')
            cur.execute('''
                SELECT column_name FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = 'comments'
            ''')
            actual = {row['column_name'] for row in cur.fetchall()}
            required = {'comment_id', 'post_id', 'author', 'content', 'platform',
                        'status', 'ai_reply', 'received_at', 'retry_count',
                        'error_message', 'updated_at'}
            missing = required - actual
            if missing:
                raise RuntimeError(f'Supabase comments table missing columns: {sorted(missing)}')


def save_comment(comment):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute('''
                INSERT INTO public.comments
                (comment_id, post_id, author, content, platform, received_at)
                VALUES (%s, %s, %s, %s, %s, %s)
            ''', (comment.comment_id, comment.post_id, comment.author,
                  comment.content, comment.platform, datetime.now(timezone.utc)))


def get_comments():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT * FROM public.comments ORDER BY received_at DESC')
            return cur.fetchall()


def get_comment(comment_id):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT * FROM public.comments WHERE comment_id = %s', (comment_id,))
            return cur.fetchone()


def update_comment_reply(comment_id: str, reply: str | None, status: str):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute('''
                UPDATE public.comments SET ai_reply = %s, status = %s,
                    error_message = NULL, updated_at = NOW()
                WHERE comment_id = %s
            ''', (reply, status, comment_id))
            return cur.rowcount > 0


def queue_comment(comment_id: str):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute('''
                UPDATE public.comments SET status = 'queued', retry_count = 0,
                    error_message = NULL, updated_at = NOW()
                WHERE comment_id = %s AND status IN ('pending', 'failed', 'completed')
                RETURNING comment_id
            ''', (comment_id,))
            return cur.fetchone() is not None


def queue_pending(limit: int):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute('''
                WITH selected AS (
                    SELECT comment_id FROM public.comments
                    WHERE status = 'pending'
                    ORDER BY received_at ASC
                    FOR UPDATE SKIP LOCKED LIMIT %s
                )
                UPDATE public.comments c SET status = 'queued',
                    retry_count = 0, error_message = NULL, updated_at = NOW()
                FROM selected s WHERE c.comment_id = s.comment_id
                RETURNING c.comment_id
            ''', (limit,))
            return [row['comment_id'] for row in cur.fetchall()]


def claim_next_comment():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute('''
                WITH selected AS (
                    SELECT comment_id FROM public.comments
                    WHERE status = 'queued'
                    ORDER BY updated_at ASC, received_at ASC
                    FOR UPDATE SKIP LOCKED LIMIT 1
                )
                UPDATE public.comments c SET status = 'processing', updated_at = NOW()
                FROM selected s WHERE c.comment_id = s.comment_id
                RETURNING c.*
            ''')
            return cur.fetchone()


def record_attempt(comment_id: str, count: int, error: str | None):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute('''
                UPDATE public.comments SET retry_count = %s, error_message = %s,
                    updated_at = NOW() WHERE comment_id = %s AND status = 'processing'
            ''', (count, error, comment_id))


def complete_comment(comment_id: str, reply: str):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute('''
                UPDATE public.comments SET status = 'completed', ai_reply = %s,
                    error_message = NULL, updated_at = NOW()
                WHERE comment_id = %s AND status = 'processing'
            ''', (reply, comment_id))


def fail_comment(comment_id: str, error: str):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute('''
                UPDATE public.comments SET status = 'failed', error_message = %s,
                    updated_at = NOW() WHERE comment_id = %s AND status = 'processing'
            ''', (error[:2000], comment_id))


def recover_processing():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute('''
                UPDATE public.comments SET status = 'queued', updated_at = NOW(),
                    error_message = 'Requeued after worker restart'
                WHERE status = 'processing'
            ''')
            return cur.rowcount
