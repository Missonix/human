CREATE TABLE public.people (
    person_id uuid PRIMARY KEY,
    character_id uuid NOT NULL REFERENCES public.characters (id),
    display_name text NOT NULL,
    UNIQUE (character_id, person_id)
);

CREATE TABLE public.accounts (
    account_id uuid PRIMARY KEY,
    character_id uuid NOT NULL,
    person_id uuid NOT NULL,
    channel text NOT NULL,
    account_key text NOT NULL,
    UNIQUE (channel, account_key),
    FOREIGN KEY (character_id, person_id) REFERENCES public.people (character_id, person_id)
);

CREATE TABLE public.conversations (
    conversation_id uuid PRIMARY KEY,
    character_id uuid NOT NULL,
    channel text NOT NULL,
    self_account text NOT NULL,
    channel_conversation_key text NOT NULL,
    kind text NOT NULL CHECK (kind = 'private'),
    peer_person_id uuid NOT NULL,
    version bigint NOT NULL DEFAULT 0 CHECK (version >= 0),
    read_watermark_seq bigint NOT NULL DEFAULT 0 CHECK (read_watermark_seq >= 0),
    read_receipt_sent_seq bigint NOT NULL DEFAULT 0
        CHECK (read_receipt_sent_seq BETWEEN 0 AND read_watermark_seq),
    UNIQUE (character_id, conversation_id),
    UNIQUE (channel, self_account, channel_conversation_key),
    FOREIGN KEY (character_id, peer_person_id) REFERENCES public.people (character_id, person_id)
);

CREATE TABLE public.mailbox (
    mailbox_id uuid PRIMARY KEY,
    mailbox_seq bigint GENERATED ALWAYS AS IDENTITY,
    character_id uuid NOT NULL,
    conversation_id uuid NOT NULL,
    kind text NOT NULL
        CHECK (kind IN ('read', 'later', 'rethink', 'read_receipt', 'reconcile', 'thought_done')),
    ref text NOT NULL,
    due_world_time timestamptz NOT NULL,
    status text NOT NULL CHECK (status IN ('pending', 'done', 'superseded')),
    FOREIGN KEY (character_id, conversation_id)
        REFERENCES public.conversations (character_id, conversation_id)
);

CREATE UNIQUE INDEX mailbox_one_pending_read ON public.mailbox (conversation_id)
    WHERE kind = 'read' AND status = 'pending';
CREATE UNIQUE INDEX mailbox_unique_item ON public.mailbox (conversation_id, kind, ref)
    WHERE kind <> 'read';
CREATE INDEX mailbox_pending_due ON public.mailbox (character_id, due_world_time, mailbox_seq)
    WHERE status = 'pending';

CREATE TABLE public.thoughts (
    thought_id uuid PRIMARY KEY,
    thought_seq bigint GENERATED ALWAYS AS IDENTITY,
    character_id uuid NOT NULL,
    conversation_id uuid NOT NULL,
    trigger_kind text NOT NULL CHECK (trigger_kind IN ('read', 'later', 'rethink')),
    trigger_ref text NOT NULL,
    based_on_version bigint NOT NULL CHECK (based_on_version >= 0),
    read_watermark_seq bigint NOT NULL CHECK (read_watermark_seq >= 0),
    read_world_time timestamptz NOT NULL,
    finished_world_time timestamptz,
    retry_count integer NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
    trace_id text NOT NULL,
    input_snapshot jsonb,
    status text NOT NULL CHECK (status IN ('queued', 'running', 'done', 'discarded', 'failed')),
    result jsonb,
    decision_id uuid REFERENCES public.decision_records (decision_id),
    UNIQUE (character_id, thought_id, conversation_id),
    UNIQUE (conversation_id, trigger_kind, trigger_ref),
    CHECK (status <> 'done' OR result IS NOT NULL),
    FOREIGN KEY (character_id, conversation_id)
        REFERENCES public.conversations (character_id, conversation_id)
);

CREATE UNIQUE INDEX thoughts_one_running ON public.thoughts (conversation_id)
    WHERE status = 'running';
CREATE INDEX thoughts_queued_order ON public.thoughts (character_id, thought_seq)
    WHERE status = 'queued';

CREATE TABLE public.batches (
    batch_id uuid PRIMARY KEY,
    batch_seq bigint GENERATED ALWAYS AS IDENTITY,
    character_id uuid NOT NULL,
    conversation_id uuid NOT NULL,
    thought_id uuid NOT NULL UNIQUE,
    based_on_version bigint NOT NULL CHECK (based_on_version >= 0),
    started_version bigint CHECK (started_version >= 0),
    status text NOT NULL CHECK (status IN ('planned', 'sending', 'sent', 'cancelled')),
    UNIQUE (character_id, batch_id, conversation_id),
    FOREIGN KEY (character_id, thought_id, conversation_id)
        REFERENCES public.thoughts (character_id, thought_id, conversation_id)
);

CREATE INDEX batches_open_order ON public.batches (character_id, conversation_id, batch_seq)
    WHERE status IN ('planned', 'sending');

CREATE TABLE public.outbox (
    outbox_id uuid PRIMARY KEY,
    character_id uuid NOT NULL,
    batch_id uuid NOT NULL,
    seq_in_batch integer NOT NULL CHECK (seq_in_batch > 0),
    source_message_key text NOT NULL,
    conversation_id uuid NOT NULL,
    channel text NOT NULL,
    content text NOT NULL,
    typing_seconds double precision NOT NULL
        CHECK (typing_seconds >= 0 AND typing_seconds < 'Infinity'::double precision),
    planned_world_time timestamptz NOT NULL,
    send_started_world_time timestamptz,
    sent_world_time timestamptz,
    status text NOT NULL
        CHECK (status IN ('planned', 'sending', 'sent', 'unverified', 'failed', 'cancelled')),
    decision_id uuid NOT NULL REFERENCES public.decision_records (decision_id),
    channel_receipt text,
    UNIQUE (batch_id, seq_in_batch),
    UNIQUE (channel, channel_receipt),
    UNIQUE (character_id, outbox_id, conversation_id),
    UNIQUE (character_id, outbox_id, batch_id),
    CHECK (status NOT IN ('sending', 'sent', 'unverified') OR send_started_world_time IS NOT NULL),
    CHECK ((status = 'sent') = (channel_receipt IS NOT NULL)),
    CHECK ((status = 'sent') = (sent_world_time IS NOT NULL)),
    FOREIGN KEY (character_id, batch_id, conversation_id)
        REFERENCES public.batches (character_id, batch_id, conversation_id)
);

CREATE INDEX outbox_unverified_match
    ON public.outbox (character_id, conversation_id, send_started_world_time)
    WHERE status IN ('sending', 'unverified');

CREATE TABLE public.messages (
    message_id uuid PRIMARY KEY,
    character_id uuid NOT NULL,
    conversation_id uuid NOT NULL,
    direction text NOT NULL CHECK (direction IN ('inbound', 'outbound')),
    channel_seq bigint CHECK (channel_seq > 0),
    outbox_id uuid UNIQUE,
    content text NOT NULL,
    sent_world_time timestamptz NOT NULL,
    received_world_time timestamptz NOT NULL,
    UNIQUE (conversation_id, channel_seq),
    CHECK ((direction = 'inbound') = (channel_seq IS NOT NULL)),
    CHECK ((direction = 'outbound') = (outbox_id IS NOT NULL)),
    FOREIGN KEY (character_id, conversation_id)
        REFERENCES public.conversations (character_id, conversation_id),
    FOREIGN KEY (character_id, outbox_id, conversation_id)
        REFERENCES public.outbox (character_id, outbox_id, conversation_id)
);

CREATE INDEX messages_history_order ON public.messages
    (conversation_id, sent_world_time DESC, message_id DESC);

CREATE TABLE public.reservations (
    reservation_id uuid PRIMARY KEY,
    character_id uuid NOT NULL,
    batch_id uuid NOT NULL,
    outbox_id uuid NOT NULL,
    kind text NOT NULL CHECK (kind IN ('detail', 'promise')),
    payload jsonb NOT NULL,
    status text NOT NULL CHECK (status IN ('reserved', 'committed', 'released')),
    UNIQUE (character_id, reservation_id),
    FOREIGN KEY (character_id, outbox_id, batch_id)
        REFERENCES public.outbox (character_id, outbox_id, batch_id)
);

CREATE INDEX reservations_outbox ON public.reservations (outbox_id) WHERE status = 'reserved';

CREATE TABLE public.self_facts (
    fact_id uuid PRIMARY KEY,
    character_id uuid NOT NULL,
    text text NOT NULL,
    source_reservation_id uuid NOT NULL UNIQUE,
    committed_world_time timestamptz NOT NULL,
    FOREIGN KEY (character_id, source_reservation_id)
        REFERENCES public.reservations (character_id, reservation_id)
);

CREATE TABLE public.cli_sim_deliveries (
    sim_seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    character_id uuid NOT NULL REFERENCES public.characters (id),
    self_account text NOT NULL,
    channel_conversation_key text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('message', 'read')),
    content text,
    client_ref uuid,
    up_to_seq bigint CHECK (up_to_seq > 0),
    delivered_world_time timestamptz NOT NULL,
    CHECK ((kind = 'message') = (content IS NOT NULL)),
    CHECK ((kind = 'read') = (up_to_seq IS NOT NULL)),
    CHECK (kind = 'message' OR client_ref IS NULL)
);

CREATE UNIQUE INDEX cli_sim_one_read_receipt ON public.cli_sim_deliveries
    (character_id, self_account, channel_conversation_key, up_to_seq) WHERE kind = 'read';
CREATE INDEX cli_sim_message_lookup ON public.cli_sim_deliveries
    (character_id, self_account, channel_conversation_key, delivered_world_time)
    WHERE kind = 'message';
