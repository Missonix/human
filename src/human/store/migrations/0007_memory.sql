-- Audience snapshots are canonical arrays so equality is useful for batching.
CREATE FUNCTION public.memory_audience_valid(scope text, scene text, members uuid[])
RETURNS boolean LANGUAGE sql IMMUTABLE PARALLEL SAFE AS $$
    SELECT scope IN ('self', 'public', 'audience', 'unknown')
        AND scene IN ('self', 'public', 'private', 'group', 'unknown')
        AND CASE WHEN scope = 'audience' THEN
            members IS NOT NULL AND cardinality(members) > 0
                AND members = ARRAY(SELECT DISTINCT p FROM unnest(members) AS p
                                    WHERE p IS NOT NULL ORDER BY p)
            ELSE members IS NULL
        END
$$;

ALTER TABLE public.character_state ADD COLUMN embedding_fingerprint text;

CREATE FUNCTION public.reject_embedding_fingerprint_change() RETURNS trigger
    LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION '嵌入指纹固化后不可更改' USING ERRCODE = '55000';
END;
$$;
CREATE TRIGGER character_state_embedding_fingerprint_immutable
    BEFORE UPDATE OF embedding_fingerprint ON public.character_state
    FOR EACH ROW WHEN (
        OLD.embedding_fingerprint IS NOT NULL AND
        OLD.embedding_fingerprint IS DISTINCT FROM NEW.embedding_fingerprint
    )
    EXECUTE FUNCTION public.reject_embedding_fingerprint_change();

ALTER TABLE public.people
    ADD COLUMN relationship_tier text NOT NULL DEFAULT 'stranger'
        CHECK (relationship_tier IN ('stranger', 'acquaintance', 'friend', 'close_friend')),
    ADD COLUMN entity_kind text NOT NULL DEFAULT 'user' CHECK (entity_kind IN ('user', 'npc')),
    ADD COLUMN origin text NOT NULL DEFAULT 'chat' CHECK (origin IN ('seed', 'chat', 'mentioned')),
    ADD COLUMN npc_key text,
    ADD COLUMN status text NOT NULL DEFAULT 'active' CHECK (status IN ('candidate', 'active'));
CREATE UNIQUE INDEX people_seed_npc ON public.people (character_id, npc_key)
    WHERE npc_key IS NOT NULL;

ALTER TABLE public.conversations
    DROP CONSTRAINT conversations_kind_check,
    ALTER COLUMN peer_person_id DROP NOT NULL,
    ADD COLUMN display_name text,
    ADD CONSTRAINT conversations_kind_check CHECK (kind IN ('private', 'group')),
    ADD CHECK ((kind = 'private') = (peer_person_id IS NOT NULL)),
    ADD CHECK (kind = 'private' OR display_name IS NOT NULL);

CREATE TABLE public.conversation_members (
    character_id uuid NOT NULL,
    conversation_id uuid NOT NULL,
    person_id uuid NOT NULL,
    joined_world_time timestamptz NOT NULL,
    left_world_time timestamptz,
    PRIMARY KEY (character_id, conversation_id, person_id, joined_world_time),
    CHECK (left_world_time IS NULL OR left_world_time >= joined_world_time),
    FOREIGN KEY (character_id, conversation_id)
        REFERENCES public.conversations (character_id, conversation_id),
    FOREIGN KEY (character_id, person_id) REFERENCES public.people (character_id, person_id)
);
CREATE UNIQUE INDEX conversation_members_one_open
    ON public.conversation_members (character_id, conversation_id, person_id)
    WHERE left_world_time IS NULL;
CREATE INDEX conversation_members_history
    ON public.conversation_members (character_id, conversation_id, joined_world_time);

INSERT INTO public.conversation_members
    (character_id, conversation_id, person_id, joined_world_time)
SELECT c.character_id, c.conversation_id, c.peer_person_id,
       least(s.life_progress_at, min(m.sent_world_time))
FROM public.conversations c
JOIN public.character_state s ON s.character_id = c.character_id
LEFT JOIN public.messages m ON m.character_id = c.character_id
    AND m.conversation_id = c.conversation_id
GROUP BY c.character_id, c.conversation_id, c.peer_person_id, s.life_progress_at;

ALTER TABLE public.messages
    ADD COLUMN ingest_seq bigint GENERATED ALWAYS AS IDENTITY,
    ADD COLUMN sender_person_id uuid,
    ADD COLUMN visibility_scope text NOT NULL DEFAULT 'unknown',
    ADD COLUMN source_scene text NOT NULL DEFAULT 'unknown',
    ADD COLUMN audience_person_ids uuid[],
    ADD COLUMN reply_to_message_id uuid,
    ADD COLUMN trusted_channel_seq bigint CHECK (trusted_channel_seq > 0),
    ADD UNIQUE (character_id, message_id),
    ADD UNIQUE (ingest_seq),
    ADD FOREIGN KEY (character_id, sender_person_id) REFERENCES public.people (character_id, person_id),
    ADD FOREIGN KEY (character_id, reply_to_message_id)
        REFERENCES public.messages (character_id, message_id),
    ADD CHECK (public.memory_audience_valid(visibility_scope, source_scene, audience_person_ids));

UPDATE public.messages m
SET visibility_scope = 'audience', source_scene = 'private',
    audience_person_ids = ARRAY[c.peer_person_id],
    sender_person_id = CASE WHEN m.direction = 'inbound' THEN c.peer_person_id END
FROM public.conversations c
WHERE c.character_id = m.character_id AND c.conversation_id = m.conversation_id
    AND c.kind = 'private';

CREATE INDEX messages_conversation_ingest
    ON public.messages (character_id, conversation_id, ingest_seq);

ALTER TABLE public.outbox
    ADD COLUMN required_visibility_scope text NOT NULL DEFAULT 'unknown',
    ADD COLUMN required_source_scene text NOT NULL DEFAULT 'unknown',
    ADD COLUMN required_audience_ids uuid[],
    ADD COLUMN fulfills_promise_run_seq bigint CHECK (fulfills_promise_run_seq > 0),
    ADD CHECK (public.memory_audience_valid(
        required_visibility_scope, required_source_scene, required_audience_ids
    ));

UPDATE public.outbox o
SET required_visibility_scope = 'audience', required_source_scene = 'private',
    required_audience_ids = ARRAY[c.peer_person_id]
FROM public.conversations c
WHERE c.character_id = o.character_id AND c.conversation_id = o.conversation_id
    AND c.kind = 'private';

ALTER TABLE public.reservations
    DROP CONSTRAINT reservations_kind_check,
    ADD CONSTRAINT reservations_kind_check
        CHECK (kind IN ('detail', 'promise', 'plan', 'self_anchor', 'blank_fact', 'staged_disclosure', 'care'));

ALTER TABLE public.promises
    DROP CONSTRAINT promises_status_check,
    ADD CONSTRAINT promises_status_check
        CHECK (status IN (
            'pending', 'asking', 'awaiting', 'fulfilled', 'satisfied', 'cancelled', 'forgotten',
            'skipped', 'exhausted'
        )),
    ADD COLUMN kind text NOT NULL DEFAULT 'promise' CHECK (kind IN ('promise', 'care')),
    ADD COLUMN asking_run_seq bigint CHECK (asking_run_seq > 0),
    ADD UNIQUE (character_id, promise_id);

UPDATE public.promises SET asking_run_seq = run_seq
WHERE status IN ('asking', 'awaiting', 'fulfilled');

UPDATE public.outbox o SET fulfills_promise_run_seq = p.asking_run_seq
FROM public.promises p
WHERE p.character_id = o.character_id AND p.conversation_id = o.conversation_id
    AND p.promise_id = o.fulfills_promise_id AND p.asking_outbox_id = o.outbox_id;

ALTER TABLE public.world_days ADD COLUMN consolidate_notes text;

ALTER TABLE public.planned_intentions
    ADD COLUMN visibility_scope text NOT NULL DEFAULT 'unknown',
    ADD COLUMN source_scene text NOT NULL DEFAULT 'unknown',
    ADD COLUMN audience_person_ids uuid[],
    ADD CHECK (public.memory_audience_valid(visibility_scope, source_scene, audience_person_ids));

UPDATE public.planned_intentions p
SET visibility_scope = o.required_visibility_scope, source_scene = o.required_source_scene,
    audience_person_ids = o.required_audience_ids
FROM public.reservations r
JOIN public.outbox o USING (character_id, outbox_id, batch_id)
WHERE r.character_id = p.character_id AND r.reservation_id = p.source_reservation_id;

ALTER TABLE public.schedule_blocks
    ADD COLUMN visibility_scope text NOT NULL DEFAULT 'self',
    ADD COLUMN source_scene text NOT NULL DEFAULT 'self',
    ADD COLUMN audience_person_ids uuid[],
    ADD CHECK (public.memory_audience_valid(visibility_scope, source_scene, audience_person_ids));

UPDATE public.schedule_blocks
SET visibility_scope = 'unknown', source_scene = 'unknown'
WHERE data->>'kind' = 'intention';

UPDATE public.schedule_blocks b
SET visibility_scope = p.visibility_scope, source_scene = p.source_scene,
    audience_person_ids = p.audience_person_ids
FROM public.planned_intentions p
WHERE p.character_id = b.character_id AND p.intention_key = b.data->>'intention_key'
    AND b.data->>'kind' = 'intention';

CREATE TABLE public.message_attachments (
    character_id uuid NOT NULL,
    attachment_id uuid NOT NULL,
    message_id uuid NOT NULL,
    description text NOT NULL,
    asset_kind text NOT NULL DEFAULT 'image' CHECK (asset_kind IN ('sticker', 'photo', 'image')),
    is_marked_sticker boolean NOT NULL DEFAULT false,
    content_hash text,
    visibility_scope text NOT NULL DEFAULT 'unknown',
    source_scene text NOT NULL DEFAULT 'unknown',
    audience_person_ids uuid[],
    PRIMARY KEY (character_id, attachment_id),
    FOREIGN KEY (character_id, message_id) REFERENCES public.messages (character_id, message_id),
    CHECK (public.memory_audience_valid(visibility_scope, source_scene, audience_person_ids))
);
CREATE INDEX message_attachments_message ON public.message_attachments (character_id, message_id);

CREATE TABLE public.memory_media_assets (
    character_id uuid NOT NULL REFERENCES public.characters (id),
    asset_id uuid NOT NULL,
    content_hash text NOT NULL,
    asset_kind text NOT NULL,
    is_marked_sticker boolean NOT NULL,
    description text NOT NULL,
    scope_key text NOT NULL,
    source_message_id uuid,
    visibility_scope text NOT NULL,
    source_scene text NOT NULL,
    audience_person_ids uuid[],
    PRIMARY KEY (character_id, asset_id),
    UNIQUE (character_id, content_hash, scope_key),
    FOREIGN KEY (character_id, source_message_id) REFERENCES public.messages (character_id, message_id),
    CHECK (asset_kind = 'sticker' AND is_marked_sticker),
    CHECK (public.memory_audience_valid(visibility_scope, source_scene, audience_person_ids))
);

ALTER TABLE public.outbox ADD COLUMN sticker_asset_id uuid,
    ADD FOREIGN KEY (character_id, sticker_asset_id)
        REFERENCES public.memory_media_assets (character_id, asset_id);

ALTER TABLE public.cli_sim_deliveries ADD COLUMN sticker_asset_id uuid,
    ADD FOREIGN KEY (character_id, sticker_asset_id)
        REFERENCES public.memory_media_assets (character_id, asset_id),
    ADD CHECK (kind = 'message' OR sticker_asset_id IS NULL);

CREATE TABLE public.memory_episodes (
    character_id uuid NOT NULL REFERENCES public.characters (id),
    episode_id uuid NOT NULL,
    text text NOT NULL,
    occurred_at timestamptz NOT NULL,
    importance double precision NOT NULL DEFAULT 0.5 CHECK (importance BETWEEN 0 AND 1),
    emotion_intensity double precision NOT NULL DEFAULT 0 CHECK (emotion_intensity BETWEEN 0 AND 1),
    search_tokens text[] NOT NULL DEFAULT '{}',
    person_ids uuid[] NOT NULL DEFAULT '{}',
    embedding public.vector(1024),
    source_effect_key text,
    source_origin_key text,
    item_uid text,
    excerpt_text text,
    is_public_source boolean NOT NULL DEFAULT false,
    consolidated_at timestamptz,
    base_strength double precision NOT NULL DEFAULT 0.60 CHECK (base_strength BETWEEN 0 AND 1),
    strength double precision NOT NULL DEFAULT 0.60 CHECK (strength BETWEEN 0 AND 1),
    base_at timestamptz NOT NULL,
    deepened_at timestamptz,
    recall_count integer NOT NULL DEFAULT 0 CHECK (recall_count >= 0),
    last_recalled_at timestamptz,
    visibility_scope text NOT NULL,
    source_scene text NOT NULL,
    audience_person_ids uuid[],
    PRIMARY KEY (character_id, episode_id),
    UNIQUE (character_id, source_effect_key),
    CHECK (public.memory_audience_valid(visibility_scope, source_scene, audience_person_ids)),
    CHECK (NOT is_public_source OR
        (source_origin_key IS NOT NULL AND item_uid IS NOT NULL AND excerpt_text IS NOT NULL))
);
CREATE INDEX memory_episodes_embedding ON public.memory_episodes
    USING hnsw (embedding public.vector_cosine_ops);
CREATE INDEX memory_episodes_search ON public.memory_episodes USING gin (search_tokens);
CREATE INDEX memory_episodes_people ON public.memory_episodes USING gin (person_ids);
CREATE INDEX memory_episodes_time ON public.memory_episodes (character_id, occurred_at DESC);
CREATE INDEX memory_episodes_unconsolidated ON public.memory_episodes (character_id, occurred_at)
    WHERE consolidated_at IS NULL;

CREATE TABLE public.memory_facts (
    character_id uuid NOT NULL REFERENCES public.characters (id),
    fact_id uuid NOT NULL,
    subject text NOT NULL,
    subject_person_id uuid,
    fact_key text NOT NULL,
    value jsonb NOT NULL,
    valid_from timestamptz NOT NULL,
    valid_until timestamptz,
    recorded_world_time timestamptz NOT NULL,
    superseded_world_time timestamptz,
    embedding public.vector(1024),
    search_tokens text[] NOT NULL DEFAULT '{}',
    visibility_scope text NOT NULL,
    source_scene text NOT NULL,
    audience_person_ids uuid[],
    PRIMARY KEY (character_id, fact_id),
    FOREIGN KEY (character_id, subject_person_id) REFERENCES public.people (character_id, person_id),
    CHECK (valid_until IS NULL OR valid_from < valid_until),
    CHECK (superseded_world_time IS NULL OR recorded_world_time < superseded_world_time),
    CHECK (public.memory_audience_valid(visibility_scope, source_scene, audience_person_ids))
);
CREATE INDEX memory_facts_embedding ON public.memory_facts
    USING hnsw (embedding public.vector_cosine_ops);
CREATE INDEX memory_facts_search ON public.memory_facts USING gin (search_tokens);
CREATE INDEX memory_facts_bitemporal
    ON public.memory_facts (character_id, subject, fact_key, recorded_world_time, valid_from);

CREATE FUNCTION public.close_memory_fact_record() RETURNS trigger
    LANGUAGE plpgsql AS $$
BEGIN
    IF OLD.superseded_world_time IS NOT NULL
        OR NEW.superseded_world_time IS NULL
        OR (to_jsonb(NEW) - 'superseded_world_time')
           IS DISTINCT FROM (to_jsonb(OLD) - 'superseded_world_time')
    THEN
        RAISE EXCEPTION '只能首次关闭事实的系统记录区间' USING ERRCODE = '55000';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER memory_facts_close_record
    BEFORE UPDATE ON public.memory_facts
    FOR EACH ROW EXECUTE FUNCTION public.close_memory_fact_record();
CREATE TRIGGER memory_facts_append_only
    BEFORE DELETE OR TRUNCATE ON public.memory_facts
    FOR EACH STATEMENT EXECUTE FUNCTION public.reject_history_mutation();

CREATE TABLE public.memory_self_notes (
    character_id uuid NOT NULL REFERENCES public.characters (id),
    note_id uuid NOT NULL,
    text text NOT NULL,
    created_world_time timestamptz NOT NULL,
    source_effect_key text,
    visibility_scope text NOT NULL DEFAULT 'self',
    source_scene text NOT NULL DEFAULT 'self',
    audience_person_ids uuid[],
    PRIMARY KEY (character_id, note_id),
    UNIQUE (character_id, source_effect_key),
    CHECK (visibility_scope IN ('self', 'public') AND source_scene IN ('self', 'public')),
    CHECK (public.memory_audience_valid(visibility_scope, source_scene, audience_person_ids))
);

CREATE TABLE public.person_impressions (
    character_id uuid NOT NULL,
    person_id uuid NOT NULL,
    public_summary text,
    private_summary text,
    updated_world_time timestamptz NOT NULL,
    PRIMARY KEY (character_id, person_id),
    FOREIGN KEY (character_id, person_id) REFERENCES public.people (character_id, person_id)
);

CREATE TABLE public.person_scoped_profiles (
    character_id uuid NOT NULL,
    person_id uuid NOT NULL,
    scope_key text NOT NULL,
    visibility_scope text NOT NULL,
    source_scene text NOT NULL,
    audience_person_ids uuid[],
    display_name text NOT NULL,
    normalized_display_name text,
    aliases text[] NOT NULL DEFAULT '{}',
    profile_summary text,
    mention_count integer NOT NULL DEFAULT 0 CHECK (mention_count >= 0),
    mention_sessions integer NOT NULL DEFAULT 0 CHECK (mention_sessions BETWEEN 0 AND mention_count),
    last_mentioned_world_time timestamptz,
    promoted_at timestamptz,
    PRIMARY KEY (character_id, person_id, scope_key),
    FOREIGN KEY (character_id, person_id) REFERENCES public.people (character_id, person_id),
    CHECK (public.memory_audience_valid(visibility_scope, source_scene, audience_person_ids))
);
CREATE UNIQUE INDEX person_profiles_candidate_name
    ON public.person_scoped_profiles (character_id, normalized_display_name, scope_key)
    WHERE normalized_display_name IS NOT NULL;

INSERT INTO public.person_scoped_profiles
    (character_id, person_id, scope_key, visibility_scope, source_scene, audience_person_ids, display_name)
SELECT DISTINCT p.character_id, p.person_id, 'audience:private:' || p.person_id::text,
       'audience', 'private', ARRAY[p.person_id], p.display_name
FROM public.people p
JOIN public.conversations c ON c.character_id = p.character_id AND c.peer_person_id = p.person_id
WHERE c.kind = 'private'
ON CONFLICT DO NOTHING;

-- NPC profiles are seeded from the persisted birth data. The same operation is
-- used by seed_world and memory init, leaving any subsequent edits intact.
CREATE FUNCTION public.seed_memory_npcs(target_character uuid) RETURNS void
LANGUAGE sql AS $$
    INSERT INTO public.people (person_id, character_id, display_name, entity_kind, origin, npc_key)
    SELECT gen_random_uuid(), character_id, data->>'display_name', 'npc', 'seed', npc_key
    FROM public.world_npcs WHERE character_id = target_character
    ON CONFLICT (character_id, npc_key) WHERE npc_key IS NOT NULL DO NOTHING;

    INSERT INTO public.person_scoped_profiles
        (character_id, person_id, scope_key, visibility_scope, source_scene, display_name, profile_summary)
    SELECT p.character_id, p.person_id, 'self:self:', 'self', 'self',
           n.data->>'display_name', n.data->>'description'
    FROM public.world_npcs n JOIN public.people p USING (character_id, npc_key)
    WHERE n.character_id = target_character
    ON CONFLICT (character_id, person_id, scope_key) DO NOTHING;
$$;

SELECT public.seed_memory_npcs(character_id) FROM public.world_npcs GROUP BY character_id;

CREATE TABLE public.person_mentions (
    character_id uuid NOT NULL,
    person_id uuid NOT NULL,
    scope_key text NOT NULL,
    source_message_id uuid NOT NULL,
    session_key text NOT NULL,
    observed_world_time timestamptz NOT NULL,
    PRIMARY KEY (character_id, person_id, scope_key, source_message_id),
    FOREIGN KEY (character_id, person_id, scope_key)
        REFERENCES public.person_scoped_profiles (character_id, person_id, scope_key),
    FOREIGN KEY (character_id, source_message_id) REFERENCES public.messages (character_id, message_id)
);

CREATE TABLE public.learned_terms (
    character_id uuid NOT NULL REFERENCES public.characters (id),
    term_id uuid NOT NULL,
    term text NOT NULL,
    normalized_term text NOT NULL,
    scope_key text NOT NULL,
    visibility_scope text NOT NULL,
    source_scene text NOT NULL,
    audience_person_ids uuid[],
    origin text NOT NULL CHECK (origin IN ('seed', 'learned')),
    status text NOT NULL CHECK (status IN ('heard', 'adopted', 'faded')),
    term_kind text NOT NULL DEFAULT 'word' CHECK (term_kind IN ('word', 'emoji')),
    character_fit boolean NOT NULL DEFAULT true,
    meaning text,
    example_text text,
    last_seen_world_time timestamptz,
    last_used_world_time timestamptz,
    faded_at timestamptz,
    adopted_at timestamptz,
    use_count integer NOT NULL DEFAULT 0 CHECK (use_count >= 0),
    PRIMARY KEY (character_id, term_id),
    UNIQUE (character_id, normalized_term, scope_key),
    CHECK (public.memory_audience_valid(visibility_scope, source_scene, audience_person_ids))
);

CREATE TABLE public.term_exposures (
    character_id uuid NOT NULL,
    term_id uuid NOT NULL,
    source_kind text NOT NULL CHECK (source_kind IN ('inbound_message', 'public_source')),
    source_origin_key text NOT NULL,
    source_item_id text NOT NULL,
    session_key text NOT NULL,
    excerpt_text text NOT NULL,
    observed_world_time timestamptz NOT NULL,
    is_public_source boolean NOT NULL DEFAULT false,
    source_message_id uuid GENERATED ALWAYS AS (
        CASE WHEN source_kind = 'inbound_message' THEN source_item_id::uuid END
    ) STORED,
    PRIMARY KEY (character_id, term_id, source_kind, source_origin_key, source_item_id),
    FOREIGN KEY (character_id, term_id) REFERENCES public.learned_terms (character_id, term_id),
    FOREIGN KEY (character_id, source_message_id) REFERENCES public.messages (character_id, message_id),
    CHECK ((source_kind = 'public_source') = is_public_source)
);
CREATE UNIQUE INDEX term_exposures_inbound_once
    ON public.term_exposures (character_id, term_id, source_message_id)
    WHERE source_message_id IS NOT NULL;

CREATE TABLE public.outbox_used_terms (
    character_id uuid NOT NULL,
    outbox_id uuid NOT NULL,
    term_id uuid NOT NULL,
    applied boolean NOT NULL DEFAULT false,
    PRIMARY KEY (outbox_id, term_id),
    FOREIGN KEY (character_id, outbox_id) REFERENCES public.outbox (character_id, outbox_id),
    FOREIGN KEY (character_id, term_id) REFERENCES public.learned_terms (character_id, term_id)
);

CREATE TABLE public.staged_disclosures (
    character_id uuid NOT NULL,
    conversation_id uuid NOT NULL,
    topic_key text NOT NULL,
    current_stage integer NOT NULL CHECK (current_stage BETWEEN 1 AND 2),
    stage_delivered_world_time timestamptz NOT NULL,
    stage_delivered_channel_seq bigint CHECK (stage_delivered_channel_seq > 0),
    PRIMARY KEY (character_id, conversation_id, topic_key),
    FOREIGN KEY (character_id, conversation_id)
        REFERENCES public.conversations (character_id, conversation_id)
);

CREATE TABLE public.conversation_digest_cursors (
    character_id uuid NOT NULL,
    conversation_id uuid NOT NULL,
    last_digested_ingest_seq bigint NOT NULL DEFAULT 0 CHECK (last_digested_ingest_seq >= 0),
    last_digest_world_time timestamptz,
    first_pending_world_time timestamptz,
    last_pending_world_time timestamptz,
    pending_count bigint NOT NULL DEFAULT 0 CHECK (pending_count >= 0),
    blocked_at_seq bigint,
    retry_after_world_time timestamptz,
    force_through_ingest_seq bigint,
    PRIMARY KEY (character_id, conversation_id),
    FOREIGN KEY (character_id, conversation_id)
        REFERENCES public.conversations (character_id, conversation_id)
);

CREATE TABLE public.memory_jobs (
    job_id uuid PRIMARY KEY,
    character_id uuid NOT NULL REFERENCES public.characters (id),
    kind text NOT NULL CHECK (kind IN ('digest', 'consolidate', 'embed_backfill')),
    conversation_id uuid,
    dedupe_key text NOT NULL,
    status text NOT NULL CHECK (status IN ('queued', 'running', 'done', 'applied', 'failed')),
    due_world_time timestamptz NOT NULL,
    attempt_count integer NOT NULL DEFAULT 0 CHECK (attempt_count BETWEEN 0 AND 5),
    payload jsonb NOT NULL,
    result jsonb,
    created_world_time timestamptz NOT NULL,
    finished_world_time timestamptz,
    applied_world_time timestamptz,
    last_error text,
    UNIQUE (character_id, job_id),
    FOREIGN KEY (character_id, conversation_id)
        REFERENCES public.conversations (character_id, conversation_id),
    CHECK ((kind = 'digest') = (conversation_id IS NOT NULL)),
    CHECK ((status IN ('done', 'applied')) = (result IS NOT NULL))
);
CREATE UNIQUE INDEX memory_jobs_digest_in_flight ON public.memory_jobs (character_id, conversation_id)
    WHERE kind = 'digest' AND status IN ('queued', 'running', 'done');
CREATE UNIQUE INDEX memory_jobs_consolidate_in_flight ON public.memory_jobs (character_id)
    WHERE kind = 'consolidate' AND status IN ('queued', 'running', 'done');
CREATE UNIQUE INDEX memory_jobs_active_key ON public.memory_jobs (character_id, dedupe_key)
    WHERE status <> 'failed';
CREATE INDEX memory_jobs_work ON public.memory_jobs (character_id, status, due_world_time)
    WHERE status IN ('queued', 'running', 'done');

CREATE TABLE public.pending_consolidations (
    character_id uuid NOT NULL REFERENCES public.characters (id),
    wake_day date NOT NULL,
    triggered_at timestamptz NOT NULL,
    PRIMARY KEY (character_id, wake_day)
);

CREATE TABLE public.memory_alarms (
    character_id uuid NOT NULL,
    conversation_id uuid NOT NULL,
    due_world_time timestamptz NOT NULL,
    PRIMARY KEY (character_id, conversation_id),
    FOREIGN KEY (character_id, conversation_id)
        REFERENCES public.conversations (character_id, conversation_id)
);
CREATE INDEX memory_alarms_due ON public.memory_alarms (character_id, due_world_time);

ALTER TABLE public.thoughts ADD UNIQUE (character_id, thought_id);
CREATE TABLE public.memory_recall_log (
    character_id uuid NOT NULL,
    thought_id uuid NOT NULL,
    episode_id uuid NOT NULL,
    recalled_world_time timestamptz NOT NULL,
    PRIMARY KEY (character_id, thought_id, episode_id),
    FOREIGN KEY (character_id, thought_id) REFERENCES public.thoughts (character_id, thought_id),
    FOREIGN KEY (character_id, episode_id) REFERENCES public.memory_episodes (character_id, episode_id)
);

CREATE TABLE public.promise_evidences (
    character_id uuid NOT NULL,
    promise_id uuid NOT NULL,
    source_kind text NOT NULL CHECK (source_kind IN ('reservation', 'message')),
    source_id uuid NOT NULL,
    event_fingerprint text NOT NULL,
    source_reservation_id uuid GENERATED ALWAYS AS (
        CASE WHEN source_kind = 'reservation' THEN source_id END
    ) STORED,
    source_message_id uuid GENERATED ALWAYS AS (
        CASE WHEN source_kind = 'message' THEN source_id END
    ) STORED,
    PRIMARY KEY (character_id, promise_id, source_kind, source_id),
    UNIQUE (character_id, source_kind, source_id, event_fingerprint),
    FOREIGN KEY (character_id, promise_id) REFERENCES public.promises (character_id, promise_id),
    FOREIGN KEY (character_id, source_reservation_id)
        REFERENCES public.reservations (character_id, reservation_id),
    FOREIGN KEY (character_id, source_message_id) REFERENCES public.messages (character_id, message_id)
);

CREATE TABLE public.promise_update_evidences (
    character_id uuid NOT NULL,
    promise_id uuid NOT NULL,
    source_message_id uuid NOT NULL,
    source_ingest_seq bigint NOT NULL CHECK (source_ingest_seq > 0),
    action text NOT NULL CHECK (action IN ('reschedule', 'cancel', 'satisfied')),
    previous_run_seq bigint NOT NULL CHECK (previous_run_seq > 0),
    result_run_seq bigint NOT NULL,
    CHECK (result_run_seq = previous_run_seq + CASE WHEN action = 'reschedule' THEN 1 ELSE 0 END),
    PRIMARY KEY (character_id, promise_id, source_message_id),
    FOREIGN KEY (character_id, promise_id) REFERENCES public.promises (character_id, promise_id),
    FOREIGN KEY (character_id, source_message_id) REFERENCES public.messages (character_id, message_id)
);

CREATE TABLE public.promise_requeue_rounds (
    character_id uuid NOT NULL,
    promise_id uuid NOT NULL,
    previous_run_seq bigint NOT NULL CHECK (previous_run_seq > 0),
    PRIMARY KEY (character_id, promise_id, previous_run_seq),
    FOREIGN KEY (character_id, promise_id) REFERENCES public.promises (character_id, promise_id)
);

CREATE TABLE public.promise_message_sources (
    character_id uuid NOT NULL,
    promise_id uuid NOT NULL,
    source_message_id uuid NOT NULL,
    original_topic text NOT NULL,
    original_due_world_time timestamptz NOT NULL,
    PRIMARY KEY (character_id, source_message_id, promise_id),
    FOREIGN KEY (character_id, promise_id) REFERENCES public.promises (character_id, promise_id),
    FOREIGN KEY (character_id, source_message_id) REFERENCES public.messages (character_id, message_id)
);

CREATE TABLE public.memory_relationship_signals (
    character_id uuid NOT NULL,
    person_id uuid NOT NULL,
    signal_kind text NOT NULL,
    source_kind text NOT NULL,
    source_id uuid NOT NULL,
    observed_world_time timestamptz NOT NULL,
    payload jsonb NOT NULL DEFAULT '{}',
    PRIMARY KEY (character_id, person_id, signal_kind, source_kind, source_id),
    FOREIGN KEY (character_id, person_id) REFERENCES public.people (character_id, person_id)
);

-- The 0006 scheduler gave the model the full private intention. Clear derived
-- prose only on model-planned days that had such an intention in the input.
CREATE TEMP TABLE legacy_private_schedule_jobs ON COMMIT DROP AS
SELECT j.job_id, j.character_id, d.wake_date,
    COALESCE(d.schedule_source, 'model') = 'model'
        AND jsonb_typeof(j.result->'blocks') = 'array'
        AND j.result->'blocks' <> '[]'::jsonb AS used_model_blocks
FROM public.world_jobs j
JOIN public.world_days d ON d.character_id = j.character_id
    AND d.wake_date = (j.due_world_time AT TIME ZONE 'Asia/Shanghai')::date
WHERE j.kind = 'schedule' AND j.status = 'applied'
    AND EXISTS (
        SELECT 1 FROM public.planned_intentions p
        WHERE p.character_id = d.character_id AND p.target_date = d.wake_date
            AND p.visibility_scope <> 'self'
            AND CASE WHEN jsonb_typeof(j.payload->'blocks') = 'array' THEN
                j.payload->'blocks' @> jsonb_build_array(
                    jsonb_build_object('kind', 'intention', 'intention_key', p.intention_key)
                )
            ELSE p.confirmed_at <= COALESCE(j.finished_world_time, j.applied_world_time, j.due_world_time)
            END
    );

CREATE TEMP TABLE legacy_schedule_privacy_days ON COMMIT DROP AS
SELECT DISTINCT character_id, wake_date FROM pg_temp.legacy_private_schedule_jobs
WHERE used_model_blocks;

UPDATE public.schedule_blocks b
SET data = b.data || jsonb_build_object(
        'title', CASE b.data->>'kind'
            WHEN 'rest' THEN '休息' WHEN 'meal' THEN '吃饭' WHEN 'study' THEN '看资料'
            WHEN 'walk' THEN '出去走走' WHEN 'sleep' THEN '睡觉' ELSE '做点自己的事' END,
        'location', '未记录地点', 'location_changes', '[]'::jsonb,
        'event_key', NULL::text, 'intention_key', NULL::text),
    detail_text = CASE WHEN b.detail_status = 'ready' THEN '具体活动未记录。' END
FROM pg_temp.legacy_schedule_privacy_days d
WHERE b.character_id = d.character_id AND b.wake_date = d.wake_date AND NOT b.provisional
    AND b.data->>'kind' NOT IN ('hard_event', 'intention');

UPDATE public.world_jobs j
SET payload = '{"legacy_schedule_sanitized":true}', result = '{"legacy_schedule_sanitized":true}'
FROM pg_temp.legacy_private_schedule_jobs s
WHERE j.job_id = s.job_id;

-- A queued or saved detail/summary job must not restore the discarded prose.
UPDATE public.world_jobs j
SET payload = jsonb_build_object('block_id', b.block_id, 'block', b.data, 'detail_text', b.detail_text),
    result = CASE WHEN j.status IN ('done', 'applied') THEN '{}'::jsonb END
FROM public.schedule_blocks b
JOIN pg_temp.legacy_schedule_privacy_days d USING (character_id, wake_date)
WHERE j.character_id = b.character_id AND j.payload->>'block_id' = b.block_id::text
    AND j.kind IN ('elaborate_block', 'block_summary') AND NOT b.provisional
    AND b.data->>'kind' NOT IN ('hard_event', 'intention');

-- The old free-form summaries cannot identify the audience of individual
-- phrases. Rebuild unsafe ones from the block's own scope and baseline.
-- Scoped anchor views continue to expose authorized anchors independently.
CREATE TEMP TABLE legacy_summary_privacy_blocks ON COMMIT DROP AS
SELECT b.character_id, b.block_id, b.end_at, b.visibility_scope, b.source_scene, b.audience_person_ids,
    '在' || (b.data->>'location') || (b.data->>'title') || '。' AS summary
FROM public.schedule_blocks b
LEFT JOIN pg_temp.legacy_schedule_privacy_days d USING (character_id, wake_date)
WHERE NOT b.provisional AND b.actual_summary IS NOT NULL
    AND b.data->>'title' IS NOT NULL AND b.data->>'location' IS NOT NULL
    AND ((d.character_id IS NOT NULL AND b.data->>'kind' NOT IN ('hard_event', 'intention')) OR EXISTS (
        SELECT 1 FROM public.world_anchors a
        JOIN public.outbox o USING (character_id, outbox_id)
        LEFT JOIN public.messages m USING (character_id, outbox_id)
        WHERE a.character_id = b.character_id AND a.block_id = b.block_id
            AND (
                COALESCE(m.visibility_scope, o.required_visibility_scope) = 'unknown'
                OR (COALESCE(m.visibility_scope, o.required_visibility_scope) = 'audience'
                    AND (b.visibility_scope <> 'audience'
                         OR (b.source_scene = 'group'
                             AND COALESCE(m.source_scene, o.required_source_scene) = 'private')
                         OR NOT COALESCE(m.audience_person_ids, o.required_audience_ids, '{}')
                                    @> b.audience_person_ids))
            )
    ));

UPDATE public.schedule_blocks b SET actual_summary = s.summary
FROM pg_temp.legacy_summary_privacy_blocks s
WHERE b.character_id = s.character_id AND b.block_id = s.block_id;

UPDATE public.world_jobs j SET result = '{}'::jsonb
FROM pg_temp.legacy_summary_privacy_blocks s
WHERE j.character_id = s.character_id AND j.payload->>'block_id' = s.block_id::text
    AND j.kind = 'block_summary' AND j.status IN ('done', 'applied');

WITH repaired_episodes AS (
    INSERT INTO public.memory_episodes (
        character_id, episode_id, text, occurred_at, base_at, source_effect_key,
        visibility_scope, source_scene, audience_person_ids, person_ids
    )
    SELECT character_id, gen_random_uuid(), summary, end_at, end_at, 'block:' || block_id::text,
        visibility_scope, source_scene, audience_person_ids, COALESCE(audience_person_ids, '{}')
    FROM pg_temp.legacy_summary_privacy_blocks
    WHERE (visibility_scope IN ('self', 'public') AND source_scene IN ('self', 'public'))
        OR (visibility_scope = 'audience' AND source_scene <> 'unknown')
    RETURNING character_id, episode_id, text, embedding
)
INSERT INTO public.memory_jobs (
    job_id, character_id, kind, dedupe_key, status, due_world_time, created_world_time, payload
)
SELECT gen_random_uuid(), e.character_id, 'embed_backfill', 'embedding:' || e.episode_id::text,
    'queued', GREATEST(s.life_progress_at, s.world_progress_at),
    GREATEST(s.life_progress_at, s.world_progress_at),
    jsonb_build_object('episode_id', e.episode_id::text, 'text', e.text)
FROM repaired_episodes e JOIN public.character_state s USING (character_id)
WHERE e.embedding IS NULL
ON CONFLICT DO NOTHING;

-- Thoughts that finished before the upgrade must go through the new audience
-- capture before publication. Completion will issue their notification again.
WITH stale AS MATERIALIZED (
    SELECT t.thought_id, m.mailbox_id
    FROM public.thoughts t
    JOIN public.mailbox m USING (character_id, conversation_id)
    WHERE t.status = 'done' AND m.kind = 'thought_done' AND m.status = 'pending'
        AND m.ref = t.thought_id::text
        AND NOT EXISTS (SELECT 1 FROM public.batches b WHERE b.thought_id = t.thought_id)
        AND NOT COALESCE(t.input_snapshot ?& ARRAY[
            'required_visibility_scope', 'required_source_scene', 'required_audience_ids'
        ], false)
), retire AS (
    DELETE FROM public.mailbox m USING stale s WHERE m.mailbox_id = s.mailbox_id
    RETURNING s.thought_id
)
UPDATE public.thoughts t SET status = 'queued', result = CASE
        WHEN t.result @> '{"was_paused":true}'::jsonb THEN '{"was_paused":true}'::jsonb END,
    input_snapshot = NULL, skip_reason = NULL, decision_id = NULL
FROM retire r WHERE t.thought_id = r.thought_id;
