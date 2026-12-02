ALTER TABLE public.character_state
    ADD COLUMN world_seed bigint NOT NULL DEFAULT 1 CHECK (world_seed > 0),
    ADD COLUMN world_rules_version text NOT NULL DEFAULT 'm3-v1',
    ADD COLUMN world_data_version text NOT NULL DEFAULT '',
    ADD COLUMN world_progress_at timestamptz,
    ADD COLUMN world_committed_at timestamptz,
    ADD COLUMN world_state_at timestamptz;

ALTER TABLE public.alarms
    ADD COLUMN cancelled_world_time timestamptz,
    ADD UNIQUE (character_id, alarm_id);
ALTER TABLE public.outbox ADD UNIQUE (character_id, outbox_id);
ALTER TABLE public.mailbox
    ADD COLUMN reconcile_attempts integer NOT NULL DEFAULT 0 CHECK (reconcile_attempts >= 0);

-- A 0005 lookup could finish without determining whether the message was sent.
UPDATE public.mailbox AS m SET status = 'pending'
FROM public.outbox AS o
WHERE m.character_id = o.character_id AND m.conversation_id = o.conversation_id
    AND m.kind = 'reconcile' AND m.ref = o.outbox_id::text
    AND m.status = 'done' AND o.status = 'unverified';

ALTER TABLE public.reservations
    DROP CONSTRAINT reservations_kind_check,
    ADD CONSTRAINT reservations_kind_check
        CHECK (kind IN ('detail', 'promise', 'plan', 'self_anchor'));

CREATE TABLE public.world_days (
    character_id uuid NOT NULL REFERENCES public.characters (id),
    wake_date date NOT NULL,
    planned_world_time timestamptz,
    weather jsonb,
    schedule_source text CHECK (schedule_source IN ('offline', 'model', 'template')),
    PRIMARY KEY (character_id, wake_date)
);

CREATE TABLE public.schedule_blocks (
    block_id uuid PRIMARY KEY,
    character_id uuid NOT NULL,
    block_key text NOT NULL,
    wake_date date NOT NULL,
    start_at timestamptz NOT NULL,
    end_at timestamptz NOT NULL CHECK (end_at > start_at),
    valid_from timestamptz NOT NULL,
    superseded_at timestamptz CHECK (superseded_at >= valid_from),
    data jsonb NOT NULL,
    provisional boolean NOT NULL DEFAULT false,
    detail_status text NOT NULL DEFAULT 'none' CHECK (detail_status IN ('none', 'pending', 'ready')),
    detail_text text,
    actual_summary text,
    CHECK ((detail_status = 'ready') = (detail_text IS NOT NULL)),
    CHECK (NOT provisional OR (detail_status = 'none' AND actual_summary IS NULL)),
    UNIQUE (character_id, block_id),
    FOREIGN KEY (character_id, wake_date) REFERENCES public.world_days (character_id, wake_date)
);

CREATE UNIQUE INDEX schedule_blocks_current_key ON public.schedule_blocks (character_id, block_key)
    WHERE superseded_at IS NULL;
CREATE INDEX schedule_blocks_time ON public.schedule_blocks (character_id, start_at, end_at)
    WHERE superseded_at IS NULL;
CREATE INDEX schedule_blocks_history ON public.schedule_blocks (character_id, valid_from, superseded_at)
    WHERE NOT provisional;

CREATE TABLE public.body_states (
    character_id uuid NOT NULL REFERENCES public.characters (id),
    effective_at timestamptz NOT NULL,
    data jsonb NOT NULL,
    PRIMARY KEY (character_id, effective_at)
);

CREATE TABLE public.world_storylines (
    character_id uuid NOT NULL REFERENCES public.characters (id),
    storyline_key text NOT NULL,
    effective_at timestamptz NOT NULL,
    effect_key text NOT NULL,
    data jsonb NOT NULL,
    PRIMARY KEY (character_id, effect_key)
);

CREATE INDEX world_storylines_time
    ON public.world_storylines (character_id, effective_at, storyline_key);

CREATE TABLE public.world_events (
    character_id uuid NOT NULL REFERENCES public.characters (id),
    effect_key text NOT NULL,
    effective_at timestamptz NOT NULL,
    source text NOT NULL
        CHECK (source IN ('calendar', 'storyline_milestone', 'director', 'planning', 'browse')),
    summary text NOT NULL,
    data jsonb NOT NULL,
    PRIMARY KEY (character_id, effect_key)
);

CREATE INDEX world_events_time ON public.world_events (character_id, effective_at);

CREATE TABLE public.world_npcs (
    character_id uuid NOT NULL REFERENCES public.characters (id),
    npc_key text NOT NULL,
    data jsonb NOT NULL,
    PRIMARY KEY (character_id, npc_key)
);

CREATE TABLE public.character_facts (
    character_id uuid NOT NULL REFERENCES public.characters (id),
    subject text NOT NULL,
    fact_key text NOT NULL,
    effective_from timestamptz NOT NULL,
    effective_until timestamptz,
    source_event_key text NOT NULL,
    data jsonb NOT NULL,
    CHECK (effective_until IS NULL OR effective_from < effective_until),
    PRIMARY KEY (character_id, subject, fact_key, effective_from)
);

CREATE TABLE public.planned_intentions (
    character_id uuid NOT NULL REFERENCES public.characters (id),
    source_reservation_id uuid NOT NULL UNIQUE,
    intention_key text NOT NULL,
    target_date date NOT NULL,
    confirmed_at timestamptz NOT NULL,
    status text NOT NULL CHECK (status IN ('confirmed', 'scheduled', 'deferred')),
    data jsonb NOT NULL,
    PRIMARY KEY (character_id, intention_key),
    FOREIGN KEY (character_id, source_reservation_id)
        REFERENCES public.reservations (character_id, reservation_id)
);

CREATE INDEX planned_intentions_pending ON public.planned_intentions (character_id, target_date)
    WHERE status = 'confirmed';

CREATE TABLE public.world_anchors (
    character_id uuid NOT NULL REFERENCES public.characters (id),
    block_id uuid NOT NULL,
    outbox_id uuid NOT NULL,
    state_kind text NOT NULL CHECK (state_kind IN ('location', 'activity')),
    state_value text NOT NULL,
    state_verb text NOT NULL CHECK (state_verb IN ('在', '到', '回', '')),
    sent_world_time timestamptz NOT NULL,
    PRIMARY KEY (outbox_id, state_kind, state_value),
    FOREIGN KEY (character_id, block_id) REFERENCES public.schedule_blocks (character_id, block_id),
    FOREIGN KEY (character_id, outbox_id) REFERENCES public.outbox (character_id, outbox_id)
);

CREATE INDEX world_anchors_block_time ON public.world_anchors (block_id, sent_world_time);
CREATE INDEX messages_outbound_world_time ON public.messages (character_id, sent_world_time)
    WHERE direction = 'outbound';

CREATE TABLE public.world_effects (
    character_id uuid NOT NULL REFERENCES public.characters (id),
    effect_key text NOT NULL,
    applied_world_time timestamptz NOT NULL,
    PRIMARY KEY (character_id, effect_key)
);

CREATE TABLE public.world_jobs (
    job_id uuid PRIMARY KEY,
    character_id uuid NOT NULL REFERENCES public.characters (id),
    kind text NOT NULL CHECK (kind IN ('schedule', 'elaborate_block', 'block_summary', 'browse')),
    dedupe_key text NOT NULL,
    status text NOT NULL CHECK (status IN ('queued', 'running', 'done', 'applied')),
    alarm_id uuid UNIQUE,
    due_world_time timestamptz NOT NULL,
    created_world_time timestamptz NOT NULL,
    finished_world_time timestamptz,
    applied_world_time timestamptz,
    payload jsonb NOT NULL,
    result jsonb,
    UNIQUE (character_id, job_id),
    FOREIGN KEY (character_id, alarm_id) REFERENCES public.alarms (character_id, alarm_id),
    CHECK ((status IN ('done', 'applied')) = (result IS NOT NULL))
);

CREATE UNIQUE INDEX world_jobs_active_key ON public.world_jobs (character_id, dedupe_key)
    WHERE status <> 'applied';
CREATE INDEX world_jobs_work ON public.world_jobs (character_id, status, due_world_time)
    WHERE status <> 'applied';

ALTER TABLE public.thoughts
    DROP CONSTRAINT thoughts_status_check,
    ADD CONSTRAINT thoughts_status_check
        CHECK (status IN ('queued', 'running', 'done', 'discarded', 'failed', 'waiting_world')),
    ADD COLUMN waiting_job_id uuid,
    ADD FOREIGN KEY (character_id, waiting_job_id)
        REFERENCES public.world_jobs (character_id, job_id),
    ADD CHECK ((status = 'waiting_world') = (waiting_job_id IS NOT NULL));

CREATE INDEX thoughts_waiting_job ON public.thoughts (waiting_job_id)
    WHERE waiting_job_id IS NOT NULL;
