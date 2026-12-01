"""
Supabase client singleton — used for all database and auth operations.
"""

from supabase import create_client, Client
from app.config import SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, SUPABASE_ANON_KEY


def get_supabase_client() -> Client:
    """Returns a Supabase client using the service role key (full access)."""
    return create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)


def get_supabase_anon_client() -> Client:
    """Returns a Supabase client using the anon key (for auth flows)."""
    return create_client(SUPABASE_URL, SUPABASE_ANON_KEY)
