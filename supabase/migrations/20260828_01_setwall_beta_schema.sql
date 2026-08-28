-- Setwall accounts: identity, entitlements, usage ledger, per-account provider keys.
-- Kept in-repo so the schema is reviewable and re-creatable. Everything lives
-- in its own schema (setwall); nothing in public is touched. RLS enabled with
-- no policies = server-only.

create schema if not exists setwall;

create table setwall.accounts (
  id uuid primary key default gen_random_uuid(),
  email text unique not null,
  name text,
  tier text not null default 'free' check (tier in ('free','studio','auteur')),
  api_key_hash text unique not null,
  stripe_customer_id text unique,
  created_at timestamptz not null default now()
);

create table setwall.entitlements (
  account_id uuid primary key references setwall.accounts(id) on delete cascade,
  refs_kept integer not null default 0,
  refs_cap integer not null default 500,
  credits integer not null default 0,
  video_keep_allowed boolean not null default false,
  updated_at timestamptz not null default now()
);

create table setwall.usage_events (
  id bigint generated always as identity primary key,
  account_id uuid not null references setwall.accounts(id) on delete cascade,
  kind text not null,
  quantity integer not null,
  status text not null default 'captured' check (status in ('reserved','captured','released')),
  idempotency_key text unique,
  stripe_ref text,
  meta jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);
create index usage_events_account_idx on setwall.usage_events (account_id, created_at);

create table setwall.provider_keys (
  account_id uuid not null references setwall.accounts(id) on delete cascade,
  provider text not null,
  key_ciphertext text not null,
  created_at timestamptz not null default now(),
  primary key (account_id, provider)
);

alter table setwall.accounts enable row level security;
alter table setwall.entitlements enable row level security;
alter table setwall.usage_events enable row level security;
alter table setwall.provider_keys enable row level security;
