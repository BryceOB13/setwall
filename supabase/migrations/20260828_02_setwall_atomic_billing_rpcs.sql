-- Atomic money mutations. Each function runs inside the request transaction:
-- the idempotency INSERT is the gate, and a RAISE rolls back everything, so
-- ledger and entitlement can never diverge and webhook replays are no-ops.
-- An app-side read-then-patch cannot give that: it loses updates under
-- concurrency and double-grants on a redelivered webhook.

create or replace function setwall.charge_refs(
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
      return jsonb_build_object('status','duplicate','refs_kept',v_row.refs_kept,'refs_cap',v_row.refs_cap);
    end if;
  else
    insert into setwall.usage_events (account_id, kind, quantity) values (p_account, p_kind, p_n);
  end if;
  update setwall.entitlements
     set refs_kept = refs_kept + p_n, updated_at = now()
   where account_id = p_account and refs_kept + p_n <= refs_cap
   returning * into v_row;
  if v_row.account_id is null then
    raise exception 'REFS_CAP';
  end if;
  return jsonb_build_object('status','applied','refs_kept',v_row.refs_kept,'refs_cap',v_row.refs_cap);
end $$;

create or replace function setwall.release_refs(
  p_account uuid, p_n int, p_kind text
) returns jsonb language plpgsql security definer set search_path = setwall as $$
declare v_row setwall.entitlements;
begin
  insert into setwall.usage_events (account_id, kind, quantity) values (p_account, p_kind, -p_n);
  update setwall.entitlements
     set refs_kept = greatest(0, refs_kept - p_n), updated_at = now()
   where account_id = p_account returning * into v_row;
  return jsonb_build_object('status','released','refs_kept',v_row.refs_kept);
end $$;

create or replace function setwall.spend_credits(
  p_account uuid, p_n int, p_kind text
) returns jsonb language plpgsql security definer set search_path = setwall as $$
declare v_row setwall.entitlements;
begin
  insert into setwall.usage_events (account_id, kind, quantity) values (p_account, p_kind, p_n);
  update setwall.entitlements
     set credits = credits - p_n, updated_at = now()
   where account_id = p_account and credits >= p_n
   returning * into v_row;
  if v_row.account_id is null then
    raise exception 'NO_CREDITS';
  end if;
  return jsonb_build_object('status','applied','credits',v_row.credits);
end $$;

create or replace function setwall.refund_credits(
  p_account uuid, p_n int, p_kind text
) returns jsonb language plpgsql security definer set search_path = setwall as $$
declare v_row setwall.entitlements;
begin
  insert into setwall.usage_events (account_id, kind, quantity) values (p_account, p_kind, -p_n);
  update setwall.entitlements
     set credits = credits + p_n, updated_at = now()
   where account_id = p_account returning * into v_row;
  return jsonb_build_object('status','refunded','credits',v_row.credits);
end $$;

create or replace function setwall.apply_grant(
  p_account uuid, p_idem text, p_kind text, p_stripe_ref text,
  p_credits_delta int default 0, p_tier text default null,
  p_refs_cap int default null, p_video boolean default null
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
         updated_at = now()
   where account_id = p_account;
  return jsonb_build_object('status','applied');
end $$;

revoke all on function setwall.charge_refs(uuid,int,text,text) from anon, authenticated;
revoke all on function setwall.release_refs(uuid,int,text) from anon, authenticated;
revoke all on function setwall.spend_credits(uuid,int,text) from anon, authenticated;
revoke all on function setwall.refund_credits(uuid,int,text) from anon, authenticated;
revoke all on function setwall.apply_grant(uuid,text,text,text,int,text,int,boolean) from anon, authenticated;
