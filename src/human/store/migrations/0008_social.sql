CREATE TABLE public.relationships (
    character_id uuid NOT NULL,
    person_id uuid NOT NULL,
    stage text NOT NULL DEFAULT 'stranger' CHECK (stage IN (
        'stranger', 'acquaintance', 'friend', 'close_friend', 'romantic_ambiguous',
        'dating', 'cold', 'disgusted', 'blocked'
    )),
    familiarity double precision NOT NULL DEFAULT 0 CHECK (familiarity BETWEEN 0 AND 100),
    affection double precision NOT NULL DEFAULT 0 CHECK (affection BETWEEN -100 AND 100),
    trust double precision NOT NULL DEFAULT 15 CHECK (trust BETWEEN 0 AND trust_ceiling),
    trust_ceiling double precision NOT NULL DEFAULT 100 CHECK (trust_ceiling BETWEEN 0 AND 100),
    pre_betrayal_ceiling double precision CHECK (pre_betrayal_ceiling BETWEEN trust_ceiling AND 100),
    betrayal_at timestamptz,
    eligible_for_romance boolean NOT NULL DEFAULT true,
    high_affection_since timestamptz,
    dissatisfaction_warned_at timestamptz,
    busy_excuse_started_at timestamptz,
    busy_excuse_until timestamptz,
    busy_excuse_reason text,
    baseline_contact_hours double precision NOT NULL DEFAULT 168
        CHECK (baseline_contact_hours > 0 AND baseline_contact_hours < 'Infinity'),
    last_baseline_contact_at timestamptz,
    baseline_observed_hours double precision NOT NULL DEFAULT 0
        CHECK (baseline_observed_hours >= 0 AND baseline_observed_hours < 'Infinity'),
    unexcused_silent_hours double precision NOT NULL DEFAULT 0
        CHECK (unexcused_silent_hours >= 0 AND unexcused_silent_hours < 'Infinity'),
    billable_silent_hours double precision NOT NULL DEFAULT 0
        CHECK (billable_silent_hours BETWEEN 0 AND unexcused_silent_hours),
    last_neglect_checked_at timestamptz,
    last_inbound_at timestamptz,
    last_outbound_at timestamptz,
    consecutive_unanswered integer NOT NULL DEFAULT 0 CHECK (consecutive_unanswered >= 0),
    proactive_today_count integer NOT NULL DEFAULT 0 CHECK (proactive_today_count >= 0),
    proactive_day date,
    blocked_at timestamptz,
    pending_unfriend_at timestamptz,
    unfriend_cancelled_at timestamptz,
    unfriended_at timestamptz,
    PRIMARY KEY (character_id, person_id),
    FOREIGN KEY (character_id, person_id) REFERENCES public.people (character_id, person_id),
    CHECK ((pre_betrayal_ceiling IS NULL) = (betrayal_at IS NULL)),
    CHECK (eligible_for_romance OR stage NOT IN ('romantic_ambiguous', 'dating')),
    CHECK ((busy_excuse_started_at IS NULL) = (busy_excuse_until IS NULL)),
    CHECK (busy_excuse_started_at < busy_excuse_until)
);
CREATE UNIQUE INDEX relationships_one_romantic_partner
    ON public.relationships (character_id) WHERE stage IN ('romantic_ambiguous', 'dating');

ALTER TABLE public.memory_relationship_signals
    ADD COLUMN application_seq bigint GENERATED ALWAYS AS IDENTITY,
    ADD COLUMN applied_world_time timestamptz,
    ADD COLUMN delta_familiarity double precision,
    ADD COLUMN delta_affection double precision,
    ADD COLUMN delta_trust double precision,
    ADD COLUMN delta_trust_ceiling double precision,
    ADD COLUMN stage_before text,
    ADD COLUMN stage_after text,
    ADD COLUMN reason text,
    ADD COLUMN weight double precision;
CREATE INDEX memory_relationship_signal_applied
    ON public.memory_relationship_signals (character_id, person_id, applied_world_time, application_seq)
    WHERE applied_world_time IS NOT NULL;

CREATE TABLE public.message_offense_verdicts (
    character_id uuid NOT NULL,
    message_id uuid NOT NULL,
    person_id uuid NOT NULL,
    category text NOT NULL CHECK (category IN ('none', 'banter', 'minor_offense', 'severe_abuse')),
    source text NOT NULL CHECK (source IN ('rule', 'model', 'fallback')),
    reason text NOT NULL,
    decided_world_time timestamptz NOT NULL,
    PRIMARY KEY (character_id, message_id),
    FOREIGN KEY (character_id, message_id) REFERENCES public.messages (character_id, message_id),
    FOREIGN KEY (character_id, person_id) REFERENCES public.relationships (character_id, person_id)
);

CREATE TABLE public.relationship_imprints (
    imprint_id uuid PRIMARY KEY,
    character_id uuid NOT NULL,
    person_id uuid NOT NULL,
    text text NOT NULL CHECK (length(trim(text)) > 0),
    created_at timestamptz NOT NULL,
    expires_at timestamptz NOT NULL CHECK (expires_at > created_at),
    visibility_scope text NOT NULL,
    source_scene text NOT NULL,
    audience_person_ids uuid[],
    FOREIGN KEY (character_id, person_id) REFERENCES public.relationships (character_id, person_id),
    CHECK (public.memory_audience_valid(visibility_scope, source_scene, audience_person_ids))
);
CREATE INDEX relationship_imprints_recent
    ON public.relationship_imprints (character_id, person_id, created_at DESC, imprint_id DESC);

CREATE TABLE public.character_mood_states (
    mood_seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    character_id uuid NOT NULL REFERENCES public.characters (id),
    updated_at timestamptz NOT NULL,
    valence double precision NOT NULL CHECK (valence BETWEEN -1 AND 1),
    calmness double precision NOT NULL CHECK (calmness BETWEEN -1 AND 1),
    energy double precision NOT NULL CHECK (energy BETWEEN -1 AND 1),
    visibility_scope text NOT NULL,
    source_scene text NOT NULL,
    audience_person_ids uuid[],
    reason text,
    CHECK (public.memory_audience_valid(visibility_scope, source_scene, audience_person_ids))
);
CREATE INDEX character_mood_states_recent
    ON public.character_mood_states (character_id, updated_at DESC, mood_seq DESC);

CREATE TABLE public.proactive_impulses (
    impulse_id uuid PRIMARY KEY,
    character_id uuid NOT NULL,
    conversation_id uuid NOT NULL,
    person_id uuid NOT NULL,
    kind text NOT NULL CHECK (kind IN ('share_feed', 'share_self_event', 'miss_peer')),
    source_id text NOT NULL,
    dedupe_key text NOT NULL,
    cue text NOT NULL,
    visibility_scope text NOT NULL,
    source_scene text NOT NULL,
    audience_person_ids uuid[],
    status text NOT NULL CHECK (status IN ('queued', 'sent', 'expired', 'abandoned')),
    created_world_time timestamptz NOT NULL,
    finished_world_time timestamptz,
    sent_world_time timestamptz,
    UNIQUE (character_id, conversation_id, impulse_id),
    UNIQUE (character_id, dedupe_key),
    FOREIGN KEY (character_id, conversation_id)
        REFERENCES public.conversations (character_id, conversation_id),
    FOREIGN KEY (character_id, person_id) REFERENCES public.relationships (character_id, person_id),
    CHECK (public.memory_audience_valid(visibility_scope, source_scene, audience_person_ids)),
    CHECK ((status = 'sent') = (sent_world_time IS NOT NULL)),
    CHECK ((status = 'queued') = (finished_world_time IS NULL))
);
CREATE UNIQUE INDEX proactive_impulses_one_queued_per_person
    ON public.proactive_impulses (character_id, person_id) WHERE status = 'queued';
CREATE INDEX proactive_impulses_sent
    ON public.proactive_impulses (character_id, sent_world_time) WHERE status = 'sent';

CREATE TABLE public.social_jobs (
    job_id uuid PRIMARY KEY,
    character_id uuid NOT NULL,
    kind text NOT NULL CHECK (kind = 'offense_check'),
    conversation_id uuid NOT NULL,
    message_id uuid NOT NULL,
    status text NOT NULL CHECK (status IN ('queued', 'running', 'applied')),
    due_world_time timestamptz NOT NULL,
    attempt_count smallint NOT NULL DEFAULT 0 CHECK (attempt_count BETWEEN 0 AND 2),
    created_world_time timestamptz NOT NULL,
    finished_world_time timestamptz,
    applied_world_time timestamptz,
    FOREIGN KEY (character_id, conversation_id)
        REFERENCES public.conversations (character_id, conversation_id),
    FOREIGN KEY (character_id, message_id) REFERENCES public.messages (character_id, message_id),
    CHECK ((status = 'applied') = (applied_world_time IS NOT NULL))
);
CREATE UNIQUE INDEX social_jobs_offense_message
    ON public.social_jobs (character_id, message_id) WHERE kind = 'offense_check';
CREATE INDEX social_jobs_pending
    ON public.social_jobs (character_id, due_world_time, conversation_id, message_id)
    WHERE status <> 'applied';

CREATE TABLE public.social_alarms (
    character_id uuid NOT NULL REFERENCES public.characters (id),
    alarm_key text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('daily_social_tick', 'proactive_scan', 'execute_unfriend')),
    person_id uuid,
    due_world_time timestamptz NOT NULL,
    status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'done', 'cancelled')),
    payload jsonb NOT NULL DEFAULT '{}',
    completed_world_time timestamptz,
    PRIMARY KEY (character_id, alarm_key),
    FOREIGN KEY (character_id, person_id) REFERENCES public.relationships (character_id, person_id),
    CHECK ((kind = 'execute_unfriend') = (person_id IS NOT NULL)),
    CHECK ((status = 'pending') = (completed_world_time IS NULL))
);
CREATE INDEX social_alarms_due
    ON public.social_alarms (character_id, due_world_time, alarm_key) WHERE status = 'pending';

ALTER TABLE public.thoughts
    DROP CONSTRAINT thoughts_trigger_kind_check,
    ADD CONSTRAINT thoughts_trigger_kind_check
        CHECK (trigger_kind IN ('read', 'later', 'rethink', 'promise', 'proactive')),
    ADD COLUMN exclusivity_retries smallint NOT NULL DEFAULT 0 CHECK (exclusivity_retries BETWEEN 0 AND 2),
    ADD COLUMN promise_retry_ref text CHECK (promise_retry_ref IS NULL OR trigger_kind = 'rethink'),
    ADD COLUMN proactive_impulse_id uuid,
    ADD FOREIGN KEY (character_id, conversation_id, proactive_impulse_id)
        REFERENCES public.proactive_impulses (character_id, conversation_id, impulse_id),
    ADD CHECK (trigger_kind <> 'proactive' OR proactive_impulse_id IS NOT NULL);

ALTER TABLE public.outbox
    ADD COLUMN is_romantic boolean NOT NULL DEFAULT false,
    ADD COLUMN expresses_dissatisfaction boolean NOT NULL DEFAULT false,
    ADD COLUMN proactive_impulse_id uuid,
    ADD FOREIGN KEY (character_id, conversation_id, proactive_impulse_id)
        REFERENCES public.proactive_impulses (character_id, conversation_id, impulse_id);
CREATE INDEX outbox_proactive_in_flight ON public.outbox (character_id, proactive_impulse_id)
    WHERE proactive_impulse_id IS NOT NULL AND status IN ('sending', 'unverified');

ALTER TABLE public.cli_sim_deliveries
    DROP CONSTRAINT cli_sim_deliveries_kind_check,
    ADD CONSTRAINT cli_sim_deliveries_kind_check CHECK (kind IN ('message', 'read', 'unfriend'));

-- The migration snapshots existing tiers. The runtime initializer uses the same
-- initial values from human.social.models for future contacts and world seeds.
WITH npc_initials(npc_key, stage, familiarity, affection, trust, trust_ceiling, eligible) AS (
    VALUES
        ('qiqi', 'close_friend', 75, 68, 72, 100, true),
        ('ruolin', 'close_friend', 75, 68, 72, 100, true),
        ('dad', 'close_friend', 85, 75, 80, 100, false),
        ('mom', 'close_friend', 85, 75, 80, 100, false),
        ('grandma', 'close_friend', 85, 75, 80, 100, false),
        ('niangao', 'close_friend', 85, 75, 80, 100, false),
        ('daju', 'close_friend', 85, 75, 80, 100, false),
        ('xiaoyu', 'friend', 55, 35, 45, 100, true),
        ('zhao_min', 'friend', 55, 35, 45, 100, true),
        ('chen_zihao', 'acquaintance', 30, 15, 30, 100, true),
        ('advisor', 'acquaintance', 30, 15, 30, 100, true),
        ('counselor', 'acquaintance', 30, 15, 30, 100, true),
        ('zhou_yi', 'cold', 65, -25, 20, 45, true)
), tier_initials(stage, familiarity, affection, trust) AS (
    VALUES ('stranger', 0, 0, 15), ('acquaintance', 25, 12, 25),
           ('friend', 45, 32, 38), ('close_friend', 70, 60, 62)
), contact_watermarks AS (
    SELECT c.character_id, c.peer_person_id AS person_id,
           max(m.received_world_time) FILTER (WHERE m.direction = 'inbound') AS last_inbound,
           max(m.sent_world_time) FILTER (WHERE m.direction = 'outbound') AS last_outbound
    FROM public.conversations c JOIN public.messages m USING (character_id, conversation_id)
    WHERE c.kind = 'private'
    GROUP BY c.character_id, c.peer_person_id
), added AS (
    INSERT INTO public.relationships (
        character_id, person_id, stage, familiarity, affection, trust, trust_ceiling,
        eligible_for_romance, last_inbound_at, last_outbound_at, last_baseline_contact_at,
        last_neglect_checked_at
    )
    SELECT p.character_id, p.person_id, COALESCE(n.stage, t.stage),
           COALESCE(n.familiarity, t.familiarity), COALESCE(n.affection, t.affection),
           COALESCE(n.trust, t.trust), COALESCE(n.trust_ceiling, 100),
           COALESCE(n.eligible, true), w.last_inbound, w.last_outbound, w.last_inbound,
           greatest(s.life_progress_at, s.world_progress_at)
    FROM public.people p
    JOIN public.character_state s USING (character_id)
    JOIN tier_initials t ON t.stage = p.relationship_tier
    LEFT JOIN npc_initials n ON p.origin = 'seed' AND n.npc_key = p.npc_key
    LEFT JOIN contact_watermarks w USING (character_id, person_id)
    ON CONFLICT (character_id, person_id) DO NOTHING
    RETURNING character_id, person_id, stage
)
UPDATE public.people p SET relationship_tier = CASE
    WHEN r.stage IN ('cold', 'disgusted', 'blocked') THEN 'stranger'
    WHEN r.stage IN ('romantic_ambiguous', 'dating') THEN 'close_friend'
    ELSE r.stage END
FROM added r
WHERE p.character_id = r.character_id AND p.person_id = r.person_id;

INSERT INTO public.character_mood_states (
    character_id, updated_at, valence, calmness, energy, visibility_scope, source_scene
)
SELECT c.id, greatest(s.life_progress_at, s.world_progress_at), 0, 0, 0, 'self', 'self'
FROM public.characters c JOIN public.character_state s ON s.character_id = c.id
WHERE NOT EXISTS (SELECT 1 FROM public.character_mood_states m WHERE m.character_id = c.id);
