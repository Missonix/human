ALTER TABLE public.llm_calls
    ADD COLUMN reserved_cost numeric(12,6),
    ADD COLUMN finish_reason text,
    ADD COLUMN cost_source text CHECK (cost_source IN ('platform', 'estimate')),
    ALTER COLUMN started_at SET DEFAULT now(),
    DROP CONSTRAINT llm_calls_status_check,
    ADD CONSTRAINT llm_calls_status_check CHECK (
        status IN ('in_flight', 'ok', 'error', 'timeout', 'invalid_output', 'abandoned')
    );

CREATE INDEX llm_calls_world_time_idx ON public.llm_calls (world_time);
CREATE INDEX llm_calls_in_flight_started_at_idx ON public.llm_calls (started_at)
    WHERE status = 'in_flight';
CREATE INDEX llm_call_payloads_retain_until_idx ON public.llm_call_payloads (retain_until);
CREATE INDEX domain_events_llm_budget_scope_idx ON public.domain_events (
    character_id, (payload->>'scope'), seq DESC
) WHERE event_type IN ('llm.budget_soft', 'llm.budget_hard', 'llm.budget_cleared');
