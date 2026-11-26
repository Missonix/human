CREATE TABLE public.instance_identity (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    environment text NOT NULL CHECK (environment IN ('sandbox', 'rehearsal', 'qq_acceptance', 'production')),
    clock_mode text NOT NULL CHECK (clock_mode IN ('sim', 'real')),
    created_at timestamptz NOT NULL DEFAULT now(),
    created_by_version text NOT NULL,
    CHECK ((environment = 'sandbox') = (clock_mode = 'sim'))
);

CREATE TABLE public.characters (
    id uuid PRIMARY KEY,
    slug text NOT NULL UNIQUE,
    display_name text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE public.character_state (
    character_id uuid PRIMARY KEY REFERENCES public.characters (id),
    mode text NOT NULL DEFAULT 'paused' CHECK (mode IN ('normal', 'listen_only', 'paused')),
    last_heartbeat_at timestamptz,
    life_progress_at timestamptz NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE public.domain_events (
    seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    event_id uuid NOT NULL UNIQUE,
    character_id uuid NOT NULL REFERENCES public.characters (id),
    world_time timestamptz NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT now(),
    event_type text NOT NULL,
    actor text NOT NULL,
    subjects uuid[] NOT NULL DEFAULT '{}',
    payload jsonb NOT NULL DEFAULT '{}',
    trace_id text,
    span_id text,
    cause_event_id uuid,
    schema_version integer NOT NULL DEFAULT 1
);

CREATE INDEX domain_events_character_world_time_idx ON public.domain_events (character_id, world_time);
CREATE INDEX domain_events_trace_id_idx ON public.domain_events (trace_id);
CREATE INDEX domain_events_type_world_time_idx ON public.domain_events (event_type, world_time);

CREATE TABLE public.decision_records (
    decision_id uuid PRIMARY KEY,
    character_id uuid NOT NULL REFERENCES public.characters (id),
    trace_id text NOT NULL,
    world_time timestamptz NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT now(),
    trigger_kind text NOT NULL,
    trigger_ref text,
    conversation_id uuid,
    input_snapshot jsonb NOT NULL,
    decision jsonb NOT NULL,
    persona_version text NOT NULL,
    prompt_version text NOT NULL,
    params_version text NOT NULL,
    model text,
    llm_call_ids uuid[] NOT NULL DEFAULT '{}',
    schema_version integer NOT NULL DEFAULT 1
);

CREATE TABLE public.llm_calls (
    call_id uuid PRIMARY KEY,
    character_id uuid NOT NULL REFERENCES public.characters (id),
    trace_id text NOT NULL,
    span_id text NOT NULL,
    route text NOT NULL,
    provider text NOT NULL,
    model text NOT NULL,
    reasoning_effort text,
    status text NOT NULL CHECK (status IN ('in_flight', 'ok', 'error', 'timeout', 'invalid_output')),
    error_kind text,
    input_tokens integer,
    output_tokens integer,
    cached_tokens integer,
    reasoning_tokens integer,
    cost numeric(12,6),
    currency text,
    latency_ms integer,
    started_at timestamptz NOT NULL,
    finished_at timestamptz,
    world_time timestamptz NOT NULL,
    attempt integer NOT NULL DEFAULT 1,
    fallback_of uuid REFERENCES public.llm_calls (call_id),
    UNIQUE (character_id, call_id)
);

CREATE TABLE public.llm_call_payloads (
    call_id uuid PRIMARY KEY,
    character_id uuid NOT NULL,
    request jsonb NOT NULL,
    response jsonb,
    retain_until timestamptz,
    FOREIGN KEY (character_id, call_id) REFERENCES public.llm_calls (character_id, call_id)
);

CREATE TABLE public.alarms (
    alarm_id uuid PRIMARY KEY,
    character_id uuid NOT NULL REFERENCES public.characters (id),
    kind text NOT NULL,
    due_world_time timestamptz NOT NULL,
    payload jsonb NOT NULL DEFAULT '{}',
    status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'fired', 'cancelled')),
    dedupe_key text,
    created_world_time timestamptz NOT NULL,
    fired_world_time timestamptz,
    cancelled_reason text
);

CREATE UNIQUE INDEX alarms_pending_dedupe_idx ON public.alarms (character_id, dedupe_key)
    WHERE status = 'pending' AND dedupe_key IS NOT NULL;
CREATE INDEX alarms_pending_due_idx ON public.alarms (due_world_time) WHERE status = 'pending';

CREATE FUNCTION public.reject_history_mutation() RETURNS trigger
    LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION '表 % 只允许追加记录', TG_TABLE_NAME USING ERRCODE = '55000';
END;
$$;

CREATE TRIGGER instance_identity_append_only
    BEFORE UPDATE OR DELETE OR TRUNCATE ON public.instance_identity
    FOR EACH STATEMENT EXECUTE FUNCTION public.reject_history_mutation();

CREATE TRIGGER domain_events_append_only
    BEFORE UPDATE OR DELETE OR TRUNCATE ON public.domain_events
    FOR EACH STATEMENT EXECUTE FUNCTION public.reject_history_mutation();

CREATE TRIGGER decision_records_append_only
    BEFORE UPDATE OR DELETE OR TRUNCATE ON public.decision_records
    FOR EACH STATEMENT EXECUTE FUNCTION public.reject_history_mutation();
