-- The interface tier charts median latency per model over time, so
-- the benchmarks materialized view aggregates by model AND hour.
-- (GET /benchmarks and the refresh function are unchanged: they
-- address the view by name.)

drop materialized view if exists trio.benchmarks;

create materialized view trio.benchmarks as
select
    model_name,
    date_trunc('hour', served_at)       as hour,
    count(*)                            as n_inferences,
    round((percentile_cont(0.5) within group (order by latency_ms))::numeric, 2)
                                        as median_latency_ms,
    round(avg(latency_ms)::numeric, 2)  as avg_latency_ms,
    round(min(latency_ms)::numeric, 2)  as min_latency_ms,
    round(max(latency_ms)::numeric, 2)  as max_latency_ms
from trio.inferences
group by model_name, date_trunc('hour', served_at);

grant select on trio.benchmarks to anon, authenticated, service_role;
