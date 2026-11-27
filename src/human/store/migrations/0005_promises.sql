ALTER TABLE public.mailbox DROP CONSTRAINT mailbox_kind_check;
ALTER TABLE public.mailbox ADD CONSTRAINT mailbox_kind_check
    CHECK (kind IN ('read', 'later', 'rethink', 'read_receipt', 'reconcile', 'thought_done', 'promise_due'));

ALTER TABLE public.thoughts DROP CONSTRAINT thoughts_trigger_kind_check;
ALTER TABLE public.thoughts ADD CONSTRAINT thoughts_trigger_kind_check
    CHECK (trigger_kind IN ('read', 'later', 'rethink', 'promise'));
ALTER TABLE public.thoughts ADD COLUMN skip_reason text CHECK (skip_reason IN ('stale', 'paused'));

CREATE TABLE public.promises (
    promise_id uuid PRIMARY KEY,
    character_id uuid NOT NULL,
    conversation_id uuid NOT NULL,
    person_id uuid NOT NULL,
    topic text NOT NULL,
    topic_key text NOT NULL,
    when_text text NOT NULL,
    due_world_time timestamptz NOT NULL,
    status text NOT NULL CHECK (status IN ('pending', 'asking', 'awaiting', 'fulfilled', 'exhausted')),
    chances_used integer NOT NULL DEFAULT 0 CHECK (chances_used >= 0),
    run_seq bigint NOT NULL DEFAULT 1 CHECK (run_seq > 0),
    interrupts integer NOT NULL DEFAULT 0 CHECK (interrupts >= 0),
    asking_outbox_id uuid,
    fulfilled_by_outbox_id uuid,
    dedupe_key text NOT NULL UNIQUE,
    UNIQUE (character_id, promise_id, conversation_id),
    CHECK ((status IN ('asking', 'awaiting', 'fulfilled')) = (asking_outbox_id IS NOT NULL)),
    CHECK ((status = 'fulfilled') = (fulfilled_by_outbox_id IS NOT NULL)),
    CHECK (fulfilled_by_outbox_id IS NULL OR fulfilled_by_outbox_id = asking_outbox_id),
    FOREIGN KEY (character_id, conversation_id)
        REFERENCES public.conversations (character_id, conversation_id),
    FOREIGN KEY (character_id, person_id)
        REFERENCES public.people (character_id, person_id),
    FOREIGN KEY (character_id, asking_outbox_id, conversation_id)
        REFERENCES public.outbox (character_id, outbox_id, conversation_id)
        DEFERRABLE INITIALLY DEFERRED,
    FOREIGN KEY (character_id, fulfilled_by_outbox_id, conversation_id)
        REFERENCES public.outbox (character_id, outbox_id, conversation_id)
);

CREATE INDEX promises_pending_due ON public.promises (character_id, conversation_id, due_world_time)
    WHERE status = 'pending';

CREATE TABLE public.promise_sources (
    promise_id uuid NOT NULL REFERENCES public.promises (promise_id),
    reservation_id uuid NOT NULL UNIQUE REFERENCES public.reservations (reservation_id),
    PRIMARY KEY (promise_id, reservation_id)
);

ALTER TABLE public.outbox ADD COLUMN fulfills_promise_id uuid;
ALTER TABLE public.outbox ADD FOREIGN KEY (character_id, fulfills_promise_id, conversation_id)
    REFERENCES public.promises (character_id, promise_id, conversation_id);
