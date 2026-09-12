-- 2026-09-02: move the meter off "references kept".
-- PostgREST caches the schema, hence the NOTIFY at the end.
--
-- Two new meters on the entitlement row, shaped exactly like refs_kept /
-- refs_cap: a used counter, a cap, and an atomic charge/release pair whose
-- cap check lives in the UPDATE's WHERE clause, so a refused charge moves
-- nothing and the RAISE rolls the ledger row back with it (the 20260828_02
-- pattern; the app-side read-then-patch it replaced lost updates under
-- concurrency).
--
--   projects_used / projects_cap  NULL cap = unlimited. That is every tier
--     today (BILLING_DESIGN "Why the project cap had to go": a project cap
--     pushes unrelated work into one retrieval pool). The machinery exists
--     so the number is data, not a code change.
--   seats_used / seats_cap        The owner occupies a seat, so seats_used
--     starts at 1 and a cap of 1 means "just you". Starting at 0 would make
--     the invariant seats_used <= seats_cap - 1: an off-by-one that silently
--     lets a Free account invite one collaborator. NULL cap = unlimited.
--
-- refs_cap moves to 1,000 / 50,000 / 250,000 (a kept reference is about
-- 133KB all-in). Existing rows are only ever RAISED, never lowered, so a
-- hand-set cap survives the migration.

alter table setwall.entitlements
  add column if not exists projects_used integer not null default 0,
  add column if not exists projects_cap  integer,
  add column if not exists seats_used    integer not null default 1,
  add column if not exists seats_cap     integer default 1;

-- Column defaults describe the Free tier, as refs_cap's did.
alter table setwall.entitlements alter column refs_cap set default 1000;

update setwall.entitlements e
   set refs_cap = greatest(
         e.refs_cap,
         case a.tier when 'studio' then 50000 when 'auteur' then 250000 else 1000 end
       ),
       seats_cap = case a.tier when 'auteur' then 3 else 1 end,
       projects_cap = null,
       updated_at = now()
  from setwall.accounts a
 where a.id = e.account_id;

-- ── projects ──────────────────────────────────────────────────────────────

create or replace function setwall.charge_project(
  p_account uuid, p_n int, p_kind text, p_idem text default null
) returns jsonb language plpgsql security definer set search_path = setwall as $$
declare v_row setwall.entitlements;
begin
  if p_idem is not null then
    insert into setwall.usage_events (account_id, kind, quantity, idempotency_key)
    values (p_account, p_kind, p_n, p_idem)
    on conflict (idempotency_key) do nothing;
    if not found then
      select * into v_row from setwall.entitlements where account_id = p_account;
      return jsonb_build_object('status','duplicate','projects_used',v_row.projects_used,'projects_cap',v_row.projects_cap);
    end if;
  else
    insert into setwall.usage_events (account_id, kind, quantity) values (p_account, p_kind, p_n);
  end if;
  update setwall.entitlements
     set projects_used = projects_used + p_n, updated_at = now()
   where account_id = p_account
     and (projects_cap is null or projects_used + p_n <= projects_cap)
   returning * into v_row;
  if v_row.account_id is null then
    raise exception 'PROJECTS_CAP';
  end if;
  return jsonb_build_object('status','applied','projects_used',v_row.projects_used,'projects_cap',v_row.projects_cap);
end $$;

create or replace function setwall.release_project(
  p_account uuid, p_n int, p_kind text
) returns jsonb language plpgsql security definer set search_path = setwall as $$
declare v_row setwall.entitlements;
begin
  insert into setwall.usage_events (account_id, kind, quantity) values (p_account, p_kind, -p_n);
  update setwall.entitlements
     set projects_used = greatest(0, projects_used - p_n), updated_at = now()
   where account_id = p_account returning * into v_row;
  return jsonb_build_object('status','released','projects_used',v_row.projects_used);
end $$;

-- ── seats ─────────────────────────────────────────────────────────────────

create or replace function setwall.charge_seat(
  p_account uuid, p_n int, p_kind text, p_idem text default null
) returns jsonb language plpgsql security definer set search_path = setwall as $$
declare v_row setwall.entitlements;
begin
  if p_idem is not null then
    insert into setwall.usage_events (account_id, kind, quantity, idempotency_key)
    values (p_account, p_kind, p_n, p_idem)
    on conflict (idempotency_key) do nothing;
    if not found then
      select * into v_row from setwall.entitlements where account_id = p_account;
      return jsonb_build_object('status','duplicate','seats_used',v_row.seats_used,'seats_cap',v_row.seats_cap);
    end if;
  else
    insert into setwall.usage_events (account_id, kind, quantity) values (p_account, p_kind, p_n);
  end if;
  update setwall.entitlements
     set seats_used = seats_used + p_n, updated_at = now()
   where account_id = p_account
     and (seats_cap is null or seats_used + p_n <= seats_cap)
   returning * into v_row;
  if v_row.account_id is null then
    raise exception 'SEATS_CAP';
  end if;
  return jsonb_build_object('status','applied','seats_used',v_row.seats_used,'seats_cap',v_row.seats_cap);
end $$;

create or replace function setwall.release_seat(
  p_account uuid, p_n int, p_kind text
) returns jsonb language plpgsql security definer set search_path = setwall as $$
declare v_row setwall.entitlements;
begin
  insert into setwall.usage_events (account_id, kind, quantity) values (p_account, p_kind, -p_n);
  -- The floor is 1, not 0: the owner's seat is never released.
  update setwall.entitlements
     set seats_used = greatest(1, seats_used - p_n), updated_at = now()
   where account_id = p_account returning * into v_row;
  return jsonb_build_object('status','released','seats_used',v_row.seats_used);
end $$;

-- ── apply_grant: carry the two new caps ───────────────────────────────────
-- A changed parameter list makes CREATE OR REPLACE add an OVERLOAD, and two
-- overloads that differ only in defaulted trailing parameters are ambiguous
-- to PostgREST. Drop the 20260828_02 signature first.

drop function if exists setwall.apply_grant(uuid,text,text,text,int,text,int,boolean);

create or replace function setwall.apply_grant(
  p_account uuid, p_idem text, p_kind text, p_stripe_ref text,
  p_credits_delta int default 0, p_tier text default null,
  p_refs_cap int default null, p_video boolean default null,
  p_projects_cap int default null, p_seats_cap int default null
) returns jsonb language plpgsql security definer set search_path = setwall as $$
begin
  insert into setwall.usage_events (account_id, kind, quantity, idempotency_key, stripe_ref)
  values (p_account, p_kind, coalesce(p_credits_delta, 0), p_idem, p_stripe_ref)
  on conflict (idempotency_key) do nothing;
  if not found then
    return jsonb_build_object('status','duplicate');
  end if;
  if p_tier is not null then
    update setwall.accounts set tier = p_tier where id = p_account;
  end if;
  update setwall.entitlements
     set credits = credits + coalesce(p_credits_delta, 0),
         refs_cap = coalesce(p_refs_cap, refs_cap),
         video_keep_allowed = coalesce(p_video, video_keep_allowed),
         -- NULL is a legitimate value for these two (unlimited), so coalesce
         -- cannot carry "unchanged". They are applied verbatim whenever the
         -- grant moves the tier and left alone otherwise (top-ups, renewals).
         projects_cap = case when p_tier is null then projects_cap else p_projects_cap end,
         seats_cap    = case when p_tier is null then seats_cap    else p_seats_cap    end,
         updated_at = now()
   where account_id = p_account;
  return jsonb_build_object('status','applied');
end $$;

revoke all on function setwall.charge_project(uuid,int,text,text) from anon, authenticated;
revoke all on function setwall.release_project(uuid,int,text) from anon, authenticated;
revoke all on function setwall.charge_seat(uuid,int,text,text) from anon, authenticated;
revoke all on function setwall.release_seat(uuid,int,text) from anon, authenticated;
revoke all on function setwall.apply_grant(uuid,text,text,text,int,text,int,boolean,int,int) from anon, authenticated;

notify pgrst, 'reload schema';
