-- Privileges for the setwall schema: the server's service role and nobody else.
--
-- Why this file exists. PostgreSQL grants EXECUTE on every new function to
-- PUBLIC. The earlier migrations revoked EXECUTE from the anon and
-- authenticated roles by name, which leaves the PUBLIC grant in place, and
-- every role is a member of PUBLIC. The functions are SECURITY DEFINER, so
-- with that grant standing the only thing between a public API role and
-- apply_grant() was the absence of USAGE on the schema. This migration
-- removes the PUBLIC grant and states the intended privileges outright.
--
-- Rules an operator has to keep:
--   * Never grant USAGE on schema setwall to anon or authenticated. The
--     schema is exposed to the HTTP API so the server can reach it with the
--     service-role key; exposing it does not require granting it to the
--     public roles.
--   * A later migration that adds a function must revoke EXECUTE from PUBLIC
--     for it. ALTER DEFAULT PRIVILEGES ... IN SCHEMA cannot do this ahead of
--     time: per-schema defaults can only add to the global defaults, not
--     take the PUBLIC grant away. tests/test_sql_ledger.py fails if any
--     function in the schema is executable by PUBLIC, anon or authenticated.
--
-- Requires the roles anon, authenticated and service_role (present on any
-- Supabase project; create them first on plain PostgreSQL).

revoke all on schema setwall from public, anon, authenticated;
revoke all on all tables in schema setwall from public, anon, authenticated;
revoke all on all sequences in schema setwall from public, anon, authenticated;
revoke all on all functions in schema setwall from public, anon, authenticated;

grant usage on schema setwall to service_role;
grant select, insert, update, delete on all tables in schema setwall to service_role;
grant usage, select on all sequences in schema setwall to service_role;
grant execute on all functions in schema setwall to service_role;

notify pgrst, 'reload schema';
