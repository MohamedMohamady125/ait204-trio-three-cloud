-- Three-cloud transformer trio (BERT fill-mask, GPT-2 continuation,
-- T5 summarization + hand-written encoder block). Tables live in
-- their own `trio` schema (the Supabase free tier caps active
-- projects at two); the schema is exposed through PostgREST.

create schema if not exists trio;

-- One row per submitted prompt. Hash only, never the text.
create table if not exists trio.inputs (
    input_hash text primary key,              -- SHA-256 of the prompt
    created_at timestamptz not null default now()
);

-- One row per model inference.
create table if not exists trio.inferences (
    id uuid primary key default gen_random_uuid(),
    input_hash text not null references trio.inputs(input_hash),
    model_name text not null
        check (model_name in ('bert', 'gpt2', 't5', 'encoder')),
    output text not null,
    latency_ms double precision not null,
    served_at timestamptz not null default now()
);

create index if not exists idx_trio_inferences_model
    on trio.inferences (model_name, served_at desc);

-- Aggregated latency story, one row per model.
create materialized view if not exists trio.benchmarks as
select
    model_name,
    count(*)                            as n_inferences,
    round(avg(latency_ms)::numeric, 2)  as avg_latency_ms,
    round(min(latency_ms)::numeric, 2)  as min_latency_ms,
    round(max(latency_ms)::numeric, 2)  as max_latency_ms,
    max(served_at)                      as last_served_at
from trio.inferences
group by model_name;

-- The API refreshes the view before reading it.
create or replace function trio.refresh_benchmarks()
returns void
language sql
security definer
set search_path = trio
as $$
    refresh materialized view trio.benchmarks;
$$;

-- PostgREST roles need explicit privileges in a non-default schema.
grant usage on schema trio to anon, authenticated, service_role;
grant select on all tables in schema trio to anon, authenticated;
grant all on all tables in schema trio to service_role;
grant select on trio.benchmarks to anon, authenticated, service_role;
grant execute on function trio.refresh_benchmarks()
    to service_role;
alter default privileges in schema trio
    grant select on tables to anon, authenticated;
alter default privileges in schema trio
    grant all on tables to service_role;

-- RLS: anon may only read. Writes go through the API service-role key.
alter table trio.inputs enable row level security;
alter table trio.inferences enable row level security;

create policy anon_read_inputs on trio.inputs
    for select to anon using (true);
create policy anon_read_inferences on trio.inferences
    for select to anon using (true);
